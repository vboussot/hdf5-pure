//! The file an editing session reads and writes: a [`std::fs::File`], or in a page, which has no `std::fs`, the
//! files its host serves (`set_page_files`).

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use std::{io, path::Path};

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) use std::fs::File as Handle;

/// Open the file at `path` to read and write it.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) fn open_rw(path: &Path) -> io::Result<Handle> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
}

/// Write `bytes` as the whole file at `path`.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    std::fs::write(path, bytes)
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) use page::{Handle, open_rw, write};
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub use page::{PageFile, PageFiles, set_page_files};

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod page {
    use std::io::{self, Read, Seek, SeekFrom, Write};
    use std::path::Path;
    use std::sync::{Mutex, OnceLock, PoisonError};

    /// A file a page's host opened, as an editing session uses it.
    pub trait PageFile: Read + Write + Seek + Send {
        /// Its length in bytes.
        ///
        /// # Errors
        ///
        /// What the host refuses.
        fn len(&mut self) -> io::Result<u64>;
        /// Cut or extend it to `len` bytes.
        ///
        /// # Errors
        ///
        /// What the host refuses.
        fn set_len(&mut self, len: u64) -> io::Result<()>;
        /// Hand what was written to the host's storage.
        ///
        /// # Errors
        ///
        /// What the host refuses.
        fn sync_all(&mut self) -> io::Result<()>;
    }

    /// The files of a page's host.
    pub trait PageFiles: Send + Sync {
        /// The file at `path`, to read and write.
        ///
        /// # Errors
        ///
        /// What the host refuses.
        fn open_rw(&self, path: &Path) -> io::Result<Box<dyn PageFile>>;
        /// Write `bytes` as the whole file at `path`.
        ///
        /// # Errors
        ///
        /// What the host refuses.
        fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()>;
    }

    static FILES: OnceLock<Box<dyn PageFiles>> = OnceLock::new();

    /// The files editing sessions open in this page; the first registration holds.
    pub fn set_page_files(files: Box<dyn PageFiles>) {
        let _ = FILES.set(files);
    }

    fn files() -> io::Result<&'static dyn PageFiles> {
        FILES.get().map(AsRef::as_ref).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "this page registered no files to edit (set_page_files)",
            )
        })
    }

    pub(crate) fn open_rw(path: &Path) -> io::Result<Handle> {
        Ok(Handle(Mutex::new(files()?.open_rw(path)?)))
    }

    pub(crate) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
        files()?.write(path, bytes)
    }

    /// A page's file with the part of [`std::fs::File`]'s surface a session uses, a shared reference reading and
    /// writing through it as `&File` does.
    pub(crate) struct Handle(Mutex<Box<dyn PageFile>>);

    impl std::fmt::Debug for Handle {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Handle")
        }
    }

    /// [`std::fs::Metadata`]'s length.
    pub(crate) struct Metadata(u64);

    impl Metadata {
        pub(crate) fn len(&self) -> u64 {
            self.0
        }
    }

    impl Handle {
        fn with<T>(&self, run: impl FnOnce(&mut dyn PageFile) -> io::Result<T>) -> io::Result<T> {
            run(&mut **self.0.lock().unwrap_or_else(PoisonError::into_inner))
        }

        pub(crate) fn metadata(&self) -> io::Result<Metadata> {
            self.with(|file| file.len()).map(Metadata)
        }

        pub(crate) fn set_len(&self, len: u64) -> io::Result<()> {
            self.with(|file| file.set_len(len))
        }

        pub(crate) fn sync_all(&self) -> io::Result<()> {
            self.with(|file| file.sync_all())
        }

        pub(crate) fn sync_data(&self) -> io::Result<()> {
            self.sync_all()
        }
    }

    impl Read for &Handle {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.with(|file| file.read(buf))
        }
    }

    impl Write for &Handle {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.with(|file| file.write(buf))
        }

        fn flush(&mut self) -> io::Result<()> {
            self.with(|file| file.flush())
        }
    }

    impl Seek for &Handle {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.with(|file| file.seek(pos))
        }
    }

    impl Read for Handle {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            (&*self).read(buf)
        }
    }

    impl Write for Handle {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            (&*self).write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            (&*self).flush()
        }
    }

    impl Seek for Handle {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            (&*self).seek(pos)
        }
    }
}
