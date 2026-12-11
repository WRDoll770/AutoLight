//! Puts AutoLight's own source code into the program, so "Für anderen Computer einpacken" can
//! add it to the ZIP (to build AutoLight on a Mac or another PC), together with the icon and the
//! trained AI it ships with (assets/). On Windows the icon also goes into the .exe.

use std::{env, fs, path::Path};

fn main() {
    let root = env::var("CARGO_MANIFEST_DIR").expect("manifest dir");
    let root = Path::new(&root);
    let mut files = vec!["Cargo.toml".to_string(), "Cargo.lock".to_string(), "build.rs".to_string()];
    let mut srcs: Vec<String> = fs::read_dir(root.join("src"))
        .expect("src folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .filter_map(|p| p.file_name().map(|n| format!("src/{}", n.to_string_lossy())))
        .collect();
    srcs.sort();
    files.extend(srcs);
    let mut assets: Vec<String> = fs::read_dir(root.join("assets"))
        .expect("assets folder")
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| !n.starts_with('.'))
        .map(|n| format!("assets/{n}"))
        .collect();
    assets.sort();
    files.extend(assets);
    // the change log and the documentation, if there
    for f in ["CHANGELOG.md", ".gitignore"] {
        files.push(f.to_string());
    }
    for dir in ["docs"] {
        let mut more: Vec<String> = fs::read_dir(root.join(dir))
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| !n.starts_with('.'))
            .map(|n| format!("{dir}/{n}"))
            .collect();
        more.sort();
        files.extend(more);
    }
    let mut out = String::from("/// AutoLight's source code: (path, contents).\npub const SOURCES: &[(&str, &[u8])] = &[\n");
    for f in &files {
        let abs = root.join(f);
        if abs.is_file() {
            out += &format!("    ({:?}, include_bytes!({:?})),\n", f, abs.to_string_lossy());
        }
    }
    out += "];\n";
    fs::write(Path::new(&env::var("OUT_DIR").expect("out dir")).join("sources.rs"), out).expect("write sources.rs");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico").set("ProductName", "AutoLight").set("FileDescription", "AutoLight");
        // without a resource compiler AutoLight still builds, just without the icon on the .exe
        if let Err(e) = res.compile() {
            println!("cargo:warning=Icon nicht in die EXE eingebaut: {e}");
        }
    }
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=assets");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=build.rs");
    for f in ["CHANGELOG.md", ".gitignore", "docs"] {
        println!("cargo:rerun-if-changed={f}");
    }
}
