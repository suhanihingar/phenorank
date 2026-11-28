"""Download, version-pin and load the public input data.

Releases are pinned by default so that benchmark numbers are reproducible;
``manifest.json`` records the URL, SHA-256, size and internal version string of
each file so a later run can verify it is using identical inputs.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .annotations import read_hpoa
from .knowledge_base import KnowledgeBase
from .ontology import Ontology

HPO_RELEASE = "2026-09-01"
PHENOPACKET_RELEASE = "0.1.27"
HPO_BASE = "https://github.com/obophenotype/human-phenotype-ontology/releases/download/v{rel}/{f}"
PP_BASE = "https://github.com/monarch-initiative/phenopacket-store/releases/download/{rel}/{f}"
CACHE_FORMAT = 1


def release_urls(hpo_release: str = HPO_RELEASE, phenopacket_release: str = PHENOPACKET_RELEASE,
                 include_phenopackets: bool = True) -> dict[str, str]:
    urls = {f: HPO_BASE.format(rel=hpo_release, f=f) for f in ("hp.obo", "phenotype.hpoa")}
    if include_phenopackets:
        urls["all_phenopackets.zip"] = PP_BASE.format(rel=phenopacket_release, f="all_phenopackets.zip")
    return urls


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _internal_version(path: Path) -> str:
    if path.name == "hp.obo":
        with open(path, encoding="utf-8") as fh:
            for _ in range(20):
                line = fh.readline()
                if line.startswith("data-version:"):
                    return line.split(":", 1)[1].strip()
    if path.name == "phenotype.hpoa":
        with open(path, encoding="utf-8") as fh:
            for _ in range(20):
                line = fh.readline()
                if line.startswith("#version:"):
                    return line.split(":", 1)[1].strip()
    if path.suffix == ".zip":
        from .cases import phenopacket_version
        return phenopacket_version(path)
    return "unknown"


def fetch(dest: str | Path, hpo_release: str = HPO_RELEASE, phenopacket_release: str = PHENOPACKET_RELEASE,
          include_phenopackets: bool = True, force: bool = False) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    urls = release_urls(hpo_release, phenopacket_release, include_phenopackets)
    for fname, url in urls.items():
        out = dest / fname
        if out.exists() and not force:
            continue
        print(f"downloading {url}")
        tmp = out.with_suffix(out.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 (fixed https URLs)
        tmp.replace(out)
    return write_manifest(dest, urls)


def write_manifest(dest: str | Path, urls: dict[str, str] | None = None) -> Path:
    dest = Path(dest)
    urls = urls or release_urls()
    files = {}
    for fname, url in urls.items():
        p = dest / fname
        if p.exists():
            files[fname] = {"url": url, "sha256": sha256(p), "bytes": p.stat().st_size,
                            "version": _internal_version(p)}
    manifest = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": files}
    path = dest / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def verify(dest: str | Path, manifest: str | Path | None = None) -> list[str]:
    """Return a list of problems (empty when every file matches the manifest)."""
    dest = Path(dest)
    m = json.loads(Path(manifest or dest / "manifest.json").read_text())
    problems = []
    for fname, info in m["files"].items():
        p = dest / fname
        if not p.exists():
            problems.append(f"missing {fname}")
        elif sha256(p) != info["sha256"]:
            problems.append(f"checksum mismatch for {fname} (expected version {info.get('version')})")
    return problems


def load_kb(data_dir: str | Path, databases: tuple[str, ...] | None = ("OMIM",), cache: bool = True) -> KnowledgeBase:
    """Load hp.obo + phenotype.hpoa into a KnowledgeBase, with a checksum-keyed pickle cache."""
    data_dir = Path(data_dir)
    obo, hpoa = data_dir / "hp.obo", data_dir / "phenotype.hpoa"
    for p in (obo, hpoa):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run `phenorank fetch-data --dest {data_dir}` first")
    key = hashlib.sha256(
        f"{CACHE_FORMAT}|{sha256(obo)}|{sha256(hpoa)}|{databases}".encode()).hexdigest()[:16]
    cache_path = data_dir / ".cache" / f"kb-{key}.pkl"
    if cache and cache_path.exists():
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)
    onto = Ontology.from_obo(obo)
    meta, ann = read_hpoa(hpoa)
    kb = KnowledgeBase.build(onto, ann, databases=databases, meta=meta)
    if cache:
        cache_path.parent.mkdir(exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(kb, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return kb
