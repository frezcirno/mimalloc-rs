mod alloc;
mod heap;
mod init;
mod internal;
mod os;
mod page;
mod page_queue;
mod segment;
mod types;

// ------------------------------------------------------
// Standard malloc interface
// ------------------------------------------------------

pub use alloc::mi_free;
pub use alloc::mi_malloc;
pub use alloc::mi_usable_size;
pub use alloc::mi_zalloc;

// ------------------------------------------------------
// Extended functionality
// ------------------------------------------------------

const MI_SMALL_WSIZE_MAX: usize = 128;
const MI_SMALL_SIZE_MAX: usize = MI_SMALL_WSIZE_MAX * std::mem::size_of::<usize>();

// ------------------------------------------------------
// Aligned allocation
// ------------------------------------------------------

// ------------------------------------------------------
// Heaps
// ------------------------------------------------------

// ------------------------------------------------------
// Analysis
// ------------------------------------------------------

// An area of heap space contains blocks of a single size.
pub(crate) struct MiHeapArea {
    blocks: *mut u8,   // start of the area containing heap blocks
    reserved: usize,   // bytes reserved for this area (virtual)
    committed: usize,  // current available bytes for this area
    used: usize,       // bytes in use by allocated blocks
    block_size: usize, // size in bytes of each block
}

pub(crate) type MiBlockVisitFun = fn(
    heap: *mut MiHeap,
    area: *mut MiHeapArea,
    block: *mut u8,
    block_size: usize,
    arg: *mut u8,
) -> bool;

// ------------------------------------------------------
// Convenience
// ------------------------------------------------------
#[macro_export]
macro_rules! mi_malloc_tp {
    ($tp:ty) => {
        mi_malloc(std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_zalloc_tp {
    ($tp:ty) => {
        mi_zalloc(std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_calloc_tp {
    ($tp:ty, $n:expr) => {
        mi_calloc($n, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_mallocn_tp {
    ($tp:ty, $n:expr) => {
        mi_mallocn($n, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_reallocn_tp {
    ($p:expr, $tp:ty, $n:expr) => {
        mi_reallocn($p, $n, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_recalloc_tp {
    ($p:expr, $tp:ty, $n:expr) => {
        mi_recalloc($p, $n, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_heap_malloc_tp {
    ($hp:expr, $tp:ty) => {
        mi_heap_malloc($hp, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_heap_zalloc_tp {
    ($hp:expr, $tp:ty) => {
        mi_heap_zalloc($hp, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_heap_calloc_tp {
    ($hp:expr, $tp:ty, $n:expr) => {
        mi_heap_calloc($hp, $n, std::mem::size_of::<$tp>()) as *mut $tp
    };
}

#[macro_export]
macro_rules! mi_heap_mallocn_tp {
    ($hp:expr, $tp:ty, $n:expr) => {
        mi_heap_mallocn($hp, $n, std::mem::size_of::<$tp>()) as *mut $tp
    };
}
use types::MiHeap;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn malloc_and_free() {
        for i in 1..100000 {
            let n = (i * 2654435761 % i) + 1;
            let buf = unsafe { mi_malloc(n) };
            assert!(!buf.is_null());

            // write to the memory to make sure it is actually allocated
            let arr = unsafe { std::slice::from_raw_parts_mut(buf, n) };
            arr[0] = n as u8;
            arr[(n - 1) / 2] = n as u8;
            arr[n - 1] = n as u8;

            unsafe { mi_free(buf) };
        }
    }

    #[test]
    fn small_large_and_huge_zalloc() {
        let sizes = [
            1,
            8,
            24,
            128,
            1024,
            16 * 1024,
            128 * 1024,
            512 * 1024,
            1024 * 1024,
            2 * 1024 * 1024,
        ];
        let mut ptrs = Vec::with_capacity(sizes.len());
        for &sz in &sizes {
            let p = unsafe { mi_zalloc(sz) };
            assert!(!p.is_null());
            assert!(unsafe { mi_usable_size(p) } >= sz);
            let slice = unsafe { std::slice::from_raw_parts_mut(p, sz) };
            assert!(slice.iter().all(|&b| b == 0));
            slice[0] = 0x5A;
            slice[sz - 1] = 0xA5;
            ptrs.push((p, sz));
        }
        for (p, sz) in ptrs {
            let slice = unsafe { std::slice::from_raw_parts(p, sz) };
            let expected_first = if sz == 1 { 0xA5 } else { 0x5A };
            assert_eq!(slice[0], expected_first);
            assert_eq!(slice[sz - 1], 0xA5);
            unsafe { mi_free(p) };
        }
    }

    #[test]
    fn cross_thread_free_and_full_page_wakeup() {
        let (tx, rx) = mpsc::channel::<(usize, usize)>();

        let producer = thread::spawn(move || {
            // Allocate enough 64B blocks (> 2048 blocks = > two 64KiB pages) to push pages into MI_BIN_FULL
            for idx in 0..4096usize {
                let sz = 64;
                let p = unsafe { mi_malloc(sz) };
                assert!(!p.is_null());
                let slice = unsafe { std::slice::from_raw_parts_mut(p, sz) };
                slice.fill((idx & 0xFF) as u8);
                tx.send((p as usize, idx)).unwrap();
            }
        });

        let consumer = thread::spawn(move || {
            while let Ok((addr, idx)) = rx.recv() {
                let p = addr as *mut u8;
                let slice = unsafe { std::slice::from_raw_parts(p, 64) };
                assert!(slice.iter().all(|&b| b == (idx & 0xFF) as u8));
                unsafe { mi_free(p) };
            }
        });

        producer.join().unwrap();
        consumer.join().unwrap();
    }

    #[test]
    fn thread_exit_abandon_and_reclaim() {
        let mut abandoned_blocks = Vec::new();

        // Spawn short-lived threads that allocate blocks and exit without freeing them,
        // exercising mi_heap_done -> mi_segment_abandon and clean MiThreadData munmap.
        for t in 0..4usize {
            let handle = thread::spawn(move || {
                let mut local = Vec::with_capacity(256);
                for i in 0..256usize {
                    let sz = 128;
                    let p = unsafe { mi_malloc(sz) };
                    assert!(!p.is_null());
                    unsafe { std::slice::from_raw_parts_mut(p, sz) }.fill(((t + i) & 0xFF) as u8);
                    local.push((p as usize, ((t + i) & 0xFF) as u8));
                }
                local
            });
            abandoned_blocks.extend(handle.join().unwrap());
        }

        // Allocate on a new worker thread to trigger _mi_segment_try_reclaim_abandoned,
        // then free both reclaimed and newly allocated blocks.
        let reclaimer = thread::spawn(move || {
            let mut own = Vec::with_capacity(512);
            for _ in 0..512 {
                let p = unsafe { mi_malloc(128) };
                assert!(!p.is_null());
                own.push(p as usize);
            }
            for (addr, expected) in abandoned_blocks {
                let p = addr as *mut u8;
                let slice = unsafe { std::slice::from_raw_parts(p, 128) };
                assert!(slice.iter().all(|&b| b == expected));
                unsafe { mi_free(p) };
            }
            for addr in own {
                unsafe { mi_free(addr as *mut u8) };
            }
        });

        reclaimer.join().unwrap();
    }
}
