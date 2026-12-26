# mimalloc-rs

A pure-Rust manual port of Microsoft Research's [`mimalloc`](https://github.com/microsoft/mimalloc) (`v1.0.0`) general-purpose memory allocator, faithfully reproducing its 4 MiB segment layout, three-way per-page free-list sharding, and lock-free cross-thread deferred reclamation without FFI bindings to the C library.

## Background & Motivation

This repository originated as an entry for a **C-to-Rust systems software translation competition**. The challenge required migrating a non-trivial, performance-critical C system library—specifically [`microsoft/mimalloc`](https://github.com/microsoft/mimalloc) at tag `v1.0.0` ([MSR-TR-2019-18](https://www.microsoft.com/en-us/research/uploads/prod/2019/06/mimalloc-tr-v1.pdf))—into standalone Rust.

### Why a Manual Port Instead of Mechanical `c2rust`?

In the Rust ecosystem, existing crates such as [`mimalloc`](https://crates.io/crates/mimalloc) / `libmimalloc-sys` compile the upstream C source via `cc` and expose FFI wrappers for `GlobalAlloc`. Conversely, running an automated AST transpiler like `c2rust` over `mimalloc` produces verbose, unmaintainable "C-in-Rust" output because `mimalloc`'s ~3,500 lines of C lean heavily on low-level idioms that resist mechanical translation:

1. **Pointer-mask address arithmetic**: 4 MiB OS segments (`MI_SEGMENT_SIZE`) are aligned to their own size so any block pointer `p` resolves its owning segment in $O(1)$ via `p & !MI_SEGMENT_MASK`, and its owning page via shift arithmetic.
2. **Intrusive in-place free lists**: Unallocated user payload blocks directly store encoded `MiBlock` next-pointers in their first machine word.
3. **Bit-packed atomic unions**: Cross-thread freeing packs a 62-bit shifted block pointer and a 2-bit `mi_delayed_t` state machine (`MiNoDelayedFree`, `MiUseDelayedFree`, `MiDelayedFreeing`) into a single atomic word (`mi_thread_free_t`), updated via lock-free CAS loops.
4. **Thread-local heap lifecycle hooks**: Per-thread heaps rely on process constructors/destructors and `pthread_key_create` destructors to abandon live segments on thread exit so surviving threads can reclaim them.

To preserve `mimalloc`'s exact data layout and fast-path invariants while keeping the codebase readable and modular, `mimalloc-rs` was **translated manually module-by-module** (~4,230 lines of Rust across 9 modules), replacing C bitfield unions, preprocessor table generators, and pthread globals with explicit Rust wrapper types (`MiThreadFree(AtomicUsize)`, `MiPageFlags(u16)`), declarative macros (`MI_INIT!`, `QNULL!`), `thread_local!` state, and `std::sync::atomic` primitives.

For a deep dive into the underlying allocator algorithms and paper analysis, see the companion write-up: *[[MSR-TR'19] Mimalloc: Free List Sharding in Action](https://frezcirno.github.io/2026/11/21/mimalloc-free-list-sharding-in-action/)* (in Chinese).

---

## Core Design & Architecture

```text
4 MiB Segment (4 MiB-aligned virtual memory region from mmap)
 ├── Segment Header (MiSegment metadata + array of MiPage descriptors)
 ├── Page 0 (64 KiB small page, single size class)
 │    ├── free        ──► [blk] ──► [blk]   (Thread-local fast bump/pop path)
 │    ├── local_free  ──► [blk] ──► [blk]   (Same-thread free list; collected in batches)
 │    └── thread_free ──► [blk] (Atomic)    (Cross-thread lock-free CAS free list + 2-bit delayed state)
 ├── Page 1 (64 KiB small page)
 ...
 └── Page 31
```

- **Three-Way Free-List Sharding per Page**: Instead of partitioning free lists only by size class, every 64 KiB `MiPage` maintains three separate lists:
  - `free`: Popped directly on the allocation fast path (`_mi_page_malloc`) with zero atomics and zero locks, maximizing spatial locality within a single 64 KiB page.
  - `local_free`: Same-thread `mi_free` pushes returned blocks here rather than back onto `free`. Separating allocation from deallocation guarantees a deterministic **temporal cadence**—once `free` drains, `_mi_malloc_generic` collects `local_free` and `thread_free` in bulk and performs deferred maintenance.
  - `thread_free`: Non-owning threads freeing a block (`mi_free_block_mt`) push onto this atomic list via CAS, falling back to the owning heap's `thread_delayed_free` list only when waking a page previously parked in `MI_BIN_FULL`.
- **Size Classes & Direct Small-Page Lookup**:
  - Allocations $\le 1\text{ KiB}$ (`MI_SMALL_SIZE_MAX`, 128 machine words) index directly into `MiHeap::pages_free_direct` in $O(1)$ without computing a bin.
  - Allocations up to $512\text{ KiB}$ (`MI_LARGE_SIZE_MAX`) map into 64 exponentially spaced size-class bins (`_mi_bin`, ~16.7% worst-case internal fragmentation) backed by 64 KiB small pages or 4 MiB large pages; larger requests route to dedicated huge segments.
- **Thread-Local Heaps & Abandoned Segment Reclamation**:
  - Each thread owns an independent `MiHeap` and `MiTld` initialized via `#[ctor]` and `pthread_key_create`.
  - When a thread exits with live blocks still outstanding, its segments are pushed onto a global lock-free `ABANDONED` list and opportunistically reclaimed by active threads (`_mi_segment_try_reclaim_abandoned`).

### Module Mapping (`mimalloc v1.0.0` $\leftrightarrow$ `mimalloc-rs`)

| Rust Module | Upstream C Counterpart | Responsibility |
| --- | --- | --- |
| `src/types.rs` | `include/mimalloc-types.h` | Constants, `MiSegment` / `MiPage` / `MiHeap` / `MiTld` layouts, bit-packed `MiPageFlags` & atomic `MiThreadFree` |
| `src/internal.rs` | `include/mimalloc-internal.h` | Fast pointer-to-segment / pointer-to-page masks, word-size alignment, `MI_INIT!` array generation macro |
| `src/alloc.rs` | `src/alloc.c` | Fast-path `_mi_page_malloc`, `mi_malloc` / `mi_zalloc` / `mi_free`, and lock-free `mi_free_block_mt` |
| `src/page.rs` | `src/page.c` | Generic slow-path allocation, `local_free` & `thread_free` collection, page retirement, and delayed-free state transitions |
| `src/page_queue.rs` | `src/page-queue.c` | Size-class binning (`_mi_bin` via leading-zero bit scan), doubly linked `MiPageQueue` management, `pages_free_direct` updates |
| `src/segment.rs` | `src/segment.c` | 4 MiB-aligned segment allocation, page slicing, decommit/reset, and lock-free abandoned segment reclamation |
| `src/heap.rs` | `src/heap.c` | Thread-local heap creation, collection (`Normal` / `Force` / `Abandon`), and page visitor traversal |
| `src/os.rs` | `src/os.c` | Unix virtual memory primitives (`mmap`, `munmap`, `madvise` with `MADV_DONTNEED` / `MADV_FREE`) and aligned region reservation |
| `src/init.rs` | `src/init.c` | Static empty page/heap sentinels, process init/exit (`ctor`/`dtor`), and `pthread` TLS destructor registration |
| `src/lib.rs` | `include/mimalloc.h` | Crate entry point, public exports (`mi_malloc`, `mi_zalloc`, `mi_free`, `mi_usable_size`), typed allocation macros (`mi_malloc_tp!`, etc.), and multi-threaded test suite |

---

## Usage & Testing

### Requirements

- **Platform**: 64-bit Unix / Linux (`x86_64` or `aarch64`, relies on POSIX `libc` `mmap` / `madvise` / `pthread`).
- **Toolchain**: Rust 2021 edition (`cargo`).

### Example

```rust
use mimalloc_rs::{mi_free, mi_malloc};

fn main() {
    unsafe {
        let size = 256;
        let ptr = mi_malloc(size);
        assert!(!ptr.is_null());

        let slice = std::slice::from_raw_parts_mut(ptr, size);
        slice.fill(0xAB);

        mi_free(ptr);
    }
}
```

### Build & Run Tests

```bash
cargo build --release
cargo test
```

---

## Scope & Current Limitations

Because `mimalloc-rs` was built as a faithful structural translation of `mimalloc v1.0.0` under competition constraints, several production features are intentionally out of scope:

- **Unix-only OS backend**: `src/os.rs` implements `mmap`/`madvise` and `pthread` TLS hooks; Windows `VirtualAlloc` / Fiber TLS paths from upstream `mimalloc` are not included.
- **C-style unsafe pointer API**: Public entry points currently mirror `mi_malloc` / `mi_free` rather than wrapping a `#[global_allocator]` `core::alloc::GlobalAlloc` adapter.
- **No security-hardened mode**: Upstream `MI_SECURE` mitigations (guard pages, XOR-encoded free-list pointers, randomized allocation) are omitted in favor of the baseline `v1.0.0` fast path.
- **Upstream `v1.x` design**: Reflects the classic three-list segment architecture from `v1.0.0` (MSR-TR-2019-18) rather than the later `v2.x`/`v3.x` commit-mask segment redesign.

## References & License

- Daan Leijen, Benjamin Zorn, and Leonardo de Moura. *Mimalloc: Free List Sharding in Action*. Microsoft Research Technical Report MSR-TR-2019-18, June 2019.
- Upstream C implementation: [`microsoft/mimalloc`](https://github.com/microsoft/mimalloc) (MIT License).
