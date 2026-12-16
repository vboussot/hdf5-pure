//! Contiguous storage allocated zeroed: an address from creation, and no zeros written over a
//! file's end.

use hdf5_pure::{
    EditBacking, File, FileAccessProperties, FileBuilder, FormatError, Layout, MemoryStrategy,
};

fn address(file: &File, path: &str) -> u64 {
    match file.dataset(path).unwrap().layout().unwrap() {
        Layout::Contiguous {
            address: Some(address),
            ..
        } => address,
        layout => panic!("{path} has no contiguous storage: {layout:?}"),
    }
}

#[test]
fn a_writable_file_grows_over_zeroed_storage_without_writing_it() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let path = dir.path().join("volume.h5");
    let len: u64 = 256 << 20;
    let file = File::create(&path).unwrap();
    assert_eq!(file.edit_backing(), Some(EditBacking::Bounded));
    file.root()
        .create_dataset("volume", |b| {
            b.with_zeroed_storage(hdf5_pure::make_u8_type(), &[len]);
        })
        .unwrap();
    file.commit().unwrap();
    drop(file);

    let metadata = std::fs::metadata(&path).unwrap();
    assert!(metadata.len() >= len);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let written = metadata.blocks() * 512;
        assert!(
            written < 16 << 20,
            "{written} bytes written for zeroed storage"
        );
    }
    let file = File::open(&path).unwrap();
    assert!(address(&file, "volume") + len <= metadata.len());
    let volume = file.dataset("volume").unwrap();
    assert_eq!(
        volume.read_raw_region(&[len - 4096], &[4096]).unwrap(),
        vec![0u8; 4096]
    );
}

#[test]
fn zeroed_storage_over_freed_space_reads_as_zeros() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let path = dir.path().join("reuse.h5");
    for strategy in [MemoryStrategy::Bounded, MemoryStrategy::Mirrored] {
        let file = File::create(&path).unwrap();
        file.root()
            .create_dataset("ones", |b| {
                b.with_u8_data(&[1; 8192]);
            })
            .unwrap();
        file.root()
            .create_dataset("tail", |b| {
                b.with_u8_data(&[2; 16]);
            })
            .unwrap();
        file.commit().unwrap();
        drop(file);
        let freed = address(&File::open(&path).unwrap(), "ones");
        let options = FileAccessProperties::new().with_memory_strategy(strategy);
        let file = File::open_rw_with_options(&path, options).unwrap();
        file.root().delete("ones").unwrap();
        file.commit().unwrap();
        file.root()
            .create_dataset("zeros", |b| {
                b.with_zeroed_storage(hdf5_pure::make_u8_type(), &[8192]);
            })
            .unwrap();
        file.commit().unwrap();
        drop(file);
        let file = File::open(&path).unwrap();
        assert_eq!(
            address(&file, "zeros"),
            freed,
            "{strategy:?} reuses the freed space"
        );
        let zeros = file.dataset("zeros").unwrap();
        assert_eq!(zeros.read_u8().unwrap(), vec![0; 8192], "{strategy:?}");
        assert_eq!(file.dataset("tail").unwrap().read_u8().unwrap(), [2; 16]);
    }
}

#[test]
fn a_file_builder_writes_zeroed_storage() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("zeros")
        .with_zeroed_storage(hdf5_pure::make_i16_type(), &[3, 4]);
    let file = File::from_bytes(builder.finish().unwrap()).unwrap();
    assert_eq!(file.dataset("zeros").unwrap().read_i16().unwrap(), [0; 12]);
    address(&file, "zeros");
}

#[test]
fn zeroed_storage_is_contiguous_and_holds_no_data() {
    let mut builder = FileBuilder::new();
    builder
        .create_dataset("chunked")
        .with_zeroed_storage(hdf5_pure::make_u8_type(), &[8])
        .with_chunks(&[4]);
    let error = builder.finish().unwrap_err();
    assert!(
        matches!(
            error,
            hdf5_pure::Error::Format(FormatError::ConflictingDatasetStorage)
        ),
        "{error:?}"
    );
}

#[test]
fn zeroed_storage_cannot_replace_dataset_values() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let path = dir.path().join("values.h5");
    let file = File::create(&path).unwrap();
    file.root()
        .create_dataset("values", |b| {
            b.with_i32_data(&[1, 2, 3]);
        })
        .unwrap();
    file.commit().unwrap();
    let error = file
        .dataset("values")
        .unwrap()
        .write_staged(|b| {
            b.with_zeroed_storage(hdf5_pure::make_i32_type(), &[3]);
        })
        .unwrap_err();
    assert!(
        matches!(
            error,
            hdf5_pure::Error::EditUnsupported(
                "write_dataset requires element data, not zeroed storage"
            )
        ),
        "{error:?}"
    );
}
