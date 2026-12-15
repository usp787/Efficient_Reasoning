"""Lock-free Hugging Face snapshot fetcher with hash verification.

Why: on Explorer /scratch (NFSv3, local_lock=none) POSIX locks hang, so `hf download` stalls on its
.lock files. This uses plain curl (honours the cluster proxy) and verifies every file against the Hub:
LFS files by sha256, regular files by git blob sha1. Writes <dest>/MANIFEST.json.

Python >= 3.6 (xfer node has 3.6.8).
usage: python3 -I fetch_hf.py <model|dataset> <repo_id> <revision_sha> <dest_dir> [--exclude NAME ...]
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

def api(kind, repo, rev):
    base = "models" if kind == "model" else "datasets"
    url = f"https://huggingface.co/api/{base}/{repo}/revision/{rev}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)

def hashes(path):
    sha256, size = hashlib.sha256(), os.path.getsize(path)
    git = hashlib.sha1(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            sha256.update(chunk); git.update(chunk)
    return sha256.hexdigest(), git.hexdigest(), size

def main():
    kind, repo, rev, dest = sys.argv[1:5]
    excludes = set(sys.argv[sys.argv.index("--exclude") + 1:]) if "--exclude" in sys.argv else set()
    meta = api(kind, repo, rev)
    assert meta["sha"] == rev, (meta["sha"], rev)
    os.makedirs(dest, exist_ok=True)
    prefix = "" if kind == "model" else "datasets/"
    records = []
    for s in meta["siblings"]:
        name = s["rfilename"]
        if name in excludes:
            print(f"skip {name} (excluded)", flush=True); continue
        out = os.path.join(dest, name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        lfs = s.get("lfs")
        want_size = s.get("size")
        ok = False
        if os.path.exists(out):
            sha256, gitsha, size = hashes(out)
            ok = (size == want_size) and ((lfs and sha256 == lfs["sha256"]) or (not lfs and gitsha == s["blobId"]))
        if not ok:
            url = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}"
            t0 = time.time()
            part = out + ".part"
            if os.path.exists(part) and os.path.getsize(part) == want_size:
                pass  # a complete .part from an interrupted run; verified below
            else:
              subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "10",
                            "-C", "-", "-o", out + ".part", url], check=True)
            os.replace(out + ".part", out)
            sha256, gitsha, size = hashes(out)
            dt = time.time() - t0
            print(f"got  {name} {size/1e9:.3f} GB in {dt:.0f}s", flush=True)
        else:
            print(f"have {name}", flush=True)
        if size != want_size:
            sys.exit(f"SIZE MISMATCH {name}: {size} != {want_size}")
        if lfs and sha256 != lfs["sha256"]:
            sys.exit(f"SHA256 MISMATCH {name}: {sha256} != {lfs['sha256']}")
        if not lfs and gitsha != s["blobId"]:
            sys.exit(f"GIT BLOB MISMATCH {name}: {gitsha} != {s['blobId']}")
        records.append({"file": name, "size": size, "sha256": sha256,
                        "verified_against": "lfs.sha256" if lfs else "git blob sha1"})
    manifest = {"kind": kind, "repo": repo, "revision": rev, "excluded": sorted(excludes),
                "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": records}
    with open(os.path.join(dest, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"OK {repo}@{rev}: {len(records)} files verified", flush=True)

if __name__ == "__main__":
    main()
