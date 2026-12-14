"""Refresh the source-file manifest after an intentional repository update."""
import hashlib
import json
from check_release import ROOT, check, public_files


def main():
    report = check()
    target = ROOT / 'RELEASE_MANIFEST.json'
    manifest = json.loads(target.read_text(encoding='utf-8'))
    files = []
    for path in public_files():
        if path == target:
            continue
        data = path.read_bytes()
        files.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=len(data),
                          sha256=hashlib.sha256(data).hexdigest()))
    manifest.update(hash_algorithm='SHA256', self_excluded=target.name, files=files,
        total_files_excluding_self=len(files),
        total_bytes_excluding_self=sum(item['bytes'] for item in files))
    with target.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(manifest, stream, indent=2)
        stream.write('\n')
    for item in files:
        data = (ROOT / item['path']).read_bytes()
        assert len(data) == item['bytes']
        assert hashlib.sha256(data).hexdigest() == item['sha256']
    print(json.dumps(dict(status='PASS', manifest=target.name,
        source_files=len(files), public_scan=report), indent=2))


if __name__ == '__main__':
    main()
