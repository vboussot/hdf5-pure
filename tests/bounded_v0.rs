//! Bounded editing of a file with a version 0 superblock, as h5py writes by default.

use hdf5_pure::{AttrValue, EditBacking, File, FileAccessProperties, MemoryStrategy};

/// A store h5py 3.16 wrote with its default `libver` ('earliest'): superblock v0, symbol-table
/// groups. `CT/case_a` holds `arange(24, dtype=int16).reshape(2, 3, 4)`.
const H5PY_STORE: &[u8] = include_bytes!("h5py_earliest.h5");

#[cfg(target_os = "linux")]
fn high_water_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
    line.split_whitespace().nth(1).unwrap().parse().unwrap()
}

#[test]
fn edits_a_v0_file_in_bounded_memory() {
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let path = dir.path().join("store.h5");
    std::fs::write(&path, H5PY_STORE).unwrap();
    assert_eq!(H5PY_STORE[8], 0, "the fixture's superblock is version 0");

    let strict = FileAccessProperties::new().with_memory_strategy(MemoryStrategy::Bounded);
    drop(File::open_rw_with_options(&path, strict).unwrap());

    let len: usize = 256 << 20;
    #[cfg(target_os = "linux")]
    let before = high_water_kib();
    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.edit_backing(), Some(EditBacking::Bounded));
    file.group("CT")
        .unwrap()
        .create_dataset("big.tmp", |b| {
            // Zeroed pages never touched: they cost no resident memory.
            b.with_raw_data(hdf5_pure::make_u8_type(), vec![0u8; len], len as u64);
            b.set_attr("Modality", AttrValue::VarLenString("CT".into()));
        })
        .unwrap();
    file.commit().unwrap();
    file.move_link("CT/big.tmp", "CT/big").unwrap();
    file.commit().unwrap();
    file.root()
        .set_attr("Date", AttrValue::VarLenString("2026-12-15".into()))
        .unwrap();
    file.commit().unwrap();
    drop(file);

    let file = File::open_rw(&path).unwrap();
    assert_eq!(file.edit_backing(), Some(EditBacking::Bounded));
    let big = file.dataset("CT/big").unwrap();
    assert_eq!(big.shape().unwrap(), [len as u64]);
    assert_eq!(
        big.read_raw_region(&[(len / 2) as u64], &[4096]).unwrap(),
        vec![0u8; 4096]
    );
    #[cfg(target_os = "linux")]
    {
        let grown = high_water_kib() - before;
        assert!(
            grown < 64 << 10,
            "{grown} KiB above the mark for a {} MiB file",
            len >> 20
        );
    }
    let case = file.dataset("CT/case_a").unwrap();
    assert_eq!(case.read_i16().unwrap(), (0..24).collect::<Vec<i16>>());
    drop((big, case, file));

    let file = File::open(&path).unwrap();
    assert_eq!(file.group("CT").unwrap().datasets().unwrap().len(), 2);
}
