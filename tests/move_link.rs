//! Link moves staged with `File::move_link` (`H5Lmove`).

use hdf5_pure::{AttrValue, Error, File, FileBuilder};

fn build(path: &std::path::Path, len: usize) {
    let mut builder = FileBuilder::new();
    let values: Vec<f32> = (0..len).map(|i| i as f32).collect();
    let mut g = builder.create_group("g");
    g.create_dataset("x.tmp")
        .with_f32_data(&values)
        .set_attr("unit", AttrValue::AsciiString("mm".into()));
    g.create_dataset("kept").with_i32_data(&[7]);
    builder.add_group(g.finish());
    builder.create_dataset("y").with_i32_data(&[1, 2, 3]);
    let mut sub = builder.create_group("sub");
    sub.create_dataset("leaf").with_i32_data(&[4]);
    builder.add_group(sub.finish());
    builder.write(path).unwrap();
}

fn sorted(mut names: Vec<String>) -> Vec<String> {
    names.sort();
    names
}

#[test]
fn moves_a_dataset_within_and_across_groups_and_a_group_with_its_members() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f.h5");
    build(&path, 16);

    let file = File::open_rw(&path).unwrap();
    file.move_link("g/x.tmp", "g/x").unwrap();
    file.move_link("y", "g/y").unwrap();
    file.move_link("sub", "g/sub2").unwrap();
    file.commit().unwrap();
    drop(file);

    let file = File::open(&path).unwrap();
    let g = file.group("g").unwrap();
    assert_eq!(sorted(g.datasets().unwrap()), ["kept", "x", "y"]);
    assert_eq!(g.groups().unwrap(), ["sub2"]);
    assert_eq!(file.root().datasets().unwrap(), Vec::<String>::new());
    assert_eq!(file.root().groups().unwrap(), ["g"]);
    let x = file.dataset("g/x").unwrap();
    assert_eq!(
        x.read_f32().unwrap(),
        (0..16).map(|i| i as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        x.attrs().unwrap()["unit"],
        AttrValue::AsciiString("mm".into())
    );
    assert_eq!(file.dataset("g/y").unwrap().read_i32().unwrap(), [1, 2, 3]);
    assert_eq!(
        file.dataset("g/sub2/leaf").unwrap().read_i32().unwrap(),
        [4]
    );
}

#[test]
fn a_move_keeps_the_storage_where_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f.h5");
    let len = 1 << 20;
    build(&path, len);
    let before = std::fs::metadata(&path).unwrap().len();

    // The publication sequence of a staged entry replacing a committed one.
    let file = File::open_rw(&path).unwrap();
    file.copy("g/kept", "g/x").unwrap();
    file.commit().unwrap();
    file.move_link("g/x", "g/x.bak").unwrap();
    file.commit().unwrap();
    file.move_link("g/x.tmp", "g/x").unwrap();
    file.commit().unwrap();
    file.root().delete("g/x.bak").unwrap();
    file.commit().unwrap();
    drop(file);

    let after = std::fs::metadata(&path).unwrap().len();
    assert!(after < before + (len as u64) * 4 / 2, "{before} -> {after}");
    let file = File::open(&path).unwrap();
    assert_eq!(
        sorted(file.group("g").unwrap().datasets().unwrap()),
        ["kept", "x"]
    );
    let x = file.dataset("g/x").unwrap().read_f32().unwrap();
    assert_eq!(x.len(), len);
    assert_eq!(x[len - 1], (len - 1) as f32);
}

#[test]
fn refuses_a_taken_destination_and_edits_reaching_the_moved_object() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f.h5");
    build(&path, 4);
    let file = File::open_rw(&path).unwrap();
    let refused = |result: Result<(), Error>| {
        assert!(
            matches!(result, Err(Error::EditUnsupported(_))),
            "{result:?}"
        );
    };

    refused(file.move_link("/", "z"));
    refused(file.move_link("y", "/"));

    file.move_link("y", "g/kept").unwrap();
    refused(file.commit());
    // The rejected move stays staged; deleting the destination makes it a replacement.
    file.root().delete("g/kept").unwrap();
    file.commit().unwrap();
    drop(file);

    let file = File::open_rw(&path).unwrap();
    file.move_link("sub", "sub/inner").unwrap();
    refused(file.commit());
    drop(file);

    let file = File::open_rw(&path).unwrap();
    file.move_link("sub", "moved").unwrap();
    file.group("sub")
        .unwrap()
        .create_dataset("new", |b| {
            b.with_i32_data(&[1]);
        })
        .unwrap();
    refused(file.commit());
    drop(file);

    let file = File::open_rw(&path).unwrap();
    file.move_link("missing", "z").unwrap();
    file.commit().unwrap_err();
    drop(file);

    let file = File::open(&path).unwrap();
    assert_eq!(file.root().datasets().unwrap(), Vec::<String>::new());
    assert_eq!(
        file.dataset("g/kept").unwrap().read_i32().unwrap(),
        [1, 2, 3]
    );
    assert_eq!(file.dataset("sub/leaf").unwrap().read_i32().unwrap(), [4]);
}

#[test]
fn moves_a_link_out_of_and_within_a_group_storing_its_links_densely() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f.h5");
    let mut builder = FileBuilder::new();
    let mut g = builder.create_group("g");
    for i in 0..40 {
        g.create_dataset(&format!("d{i}")).with_i32_data(&[i]);
    }
    builder.add_group(g.finish());
    builder.write(&path).unwrap();

    let file = File::open_rw(&path).unwrap();
    file.move_link("g/d3", "g/moved3").unwrap();
    file.move_link("g/d5", "d5").unwrap();
    file.commit().unwrap();
    drop(file);

    let file = File::open(&path).unwrap();
    let names = file.group("g").unwrap().datasets().unwrap();
    assert_eq!(names.len(), 39);
    assert!(!names.iter().any(|n| n == "d3" || n == "d5"));
    assert_eq!(file.dataset("g/moved3").unwrap().read_i32().unwrap(), [3]);
    assert_eq!(file.dataset("d5").unwrap().read_i32().unwrap(), [5]);
    assert_eq!(file.dataset("g/d39").unwrap().read_i32().unwrap(), [39]);
}
