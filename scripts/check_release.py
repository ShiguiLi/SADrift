"""Static source, provenance and privacy checks for the public repository."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
IGNORED={'.git','__pycache__','build','dist','.pytest_cache','_artifacts'}


def public_files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file() and not any(
        part in IGNORED or part.endswith('.egg-info') for part in p.relative_to(ROOT).parts))


def check():
    files=public_files()
    manifest=json.loads((ROOT/'provenance/frozen_sources.json').read_text())
    frozen_paths={entry['path'] for entry in manifest['files']}
    original_line_endings=[]
    # Construct patterns in pieces so the scanner does not include forbidden literals.
    private=[re.compile('/'+'root(?:/|\\\\)'),re.compile('/'+'mnt/'),
             re.compile(r'\b[A-Za-z]:[\\/]'),re.compile('vision'+'-gen-ks3')]
    issues=[]
    python_files=0
    for path in files:
        relative=path.relative_to(ROOT).as_posix()
        if path.suffix in ('.pt','.pth','.ckpt','.safetensors','.npz','.npy','.png','.mp4','.zip','.log'):
            issues.append(relative+': forbidden public artifact')
        try:
            text=path.read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            issues.append(relative+': unexpected binary file')
            continue
        if any(pattern.search(text) for pattern in private):
            issues.append(relative+': private absolute path')
        if path.suffix=='.py':
            ast.parse(text,filename=relative)
            python_files+=1
        if '\r' in text and path.suffix in ('.py','.md','.toml','.yml','.json'):
            if relative in frozen_paths:
                # Preserve historical bytes; the two SHA256 checks below verify them.
                original_line_endings.append(relative)
            else:
                issues.append(relative+': non-LF generated text')
    for entry in manifest['files']:
        data=(ROOT/entry['path']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=entry['public_sha256']:
            issues.append(entry['path']+': frozen source hash mismatch')
        original=data.decode('utf-8')
        for before,after in reversed(manifest['rewrites']):
            original=original.replace(after,before)
        if hashlib.sha256(original.encode()).hexdigest()!=entry['original_sha256']:
            issues.append(entry['path']+': original source cannot be reconstructed exactly')
    metrics=json.loads((ROOT/'evaluation/sit_metrics.json').read_text())
    if len(metrics['rows'])!=4 or {row['method'] for row in metrics['rows']}!={'SADrift','SADrift+OU'}:
        issues.append('unexpected public metric variants')
    if (ROOT/'src/sadrift/_sit_backend/algorithm/gp_sampling.py').exists():
        issues.append('standalone archived sampler must not be shipped')
    expected=['README.md','LICENSE','pyproject.toml','docs/METHODS.md','docs/RELEASE_CHECKS.md',
              'docs/DIRECTORY_TREE.md','validation.json','RELEASE_MANIFEST.json',
              'examples/sit_imagenet256.py','examples/evaluate_sit.py']
    issues.extend(name+': missing required public file' for name in expected if not (ROOT/name).is_file())
    public_modules={path.name for path in (ROOT/'src/sadrift').glob('*.py')}
    if public_modules != {'__init__.py','sit.py','heun_stage.py'}:
        issues.append('unexpected public sampler module')
    if issues:
        raise ValueError('\n'.join(issues))
    return dict(status='PASS',public_files=len(files),python_files=python_files,
                private_path_matches=0,forbidden_artifacts=0,frozen_modules_checked=len(manifest['files']),
                preserved_original_line_endings=original_line_endings,
                one_installable_namespace='sadrift',standalone_archived_variant=False)


if __name__=='__main__':
    print(json.dumps(check(),indent=2))

