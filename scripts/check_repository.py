"""Check the staged Git tree's publication boundary without printing secret values."""
from pathlib import Path, PurePosixPath
import argparse
import json
import re
import subprocess

ROOT_FILES = {'.gitignore', 'README.md', 'pyproject.toml', 'requirements.txt', 'requirements-dev.txt', 'pytest.ini'}
DOCS = {'docs/USAGE.md', 'docs/ARCHITECTURE.md', 'docs/ASSETS.md'}
SECRET_PATTERNS = {
    'private_key': re.compile(r'-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----'),
    'github_token': re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})\b'),
    'aws_access_key': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    'google_api_key': re.compile(r'\bAIza[0-9A-Za-z_-]{35}\b'),
    'credential_assignment': re.compile(r'''(?i)\b(?:password|passwd|api_key|access_token|client_secret|secret_key)\s*[:=]\s*["'][^"'\r\n]{8,}["']'''),
    'url_credentials': re.compile(r'https?://[^\s/:@]+:[^\s/@]+@'),
    'machine_home_path': re.compile(r'/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+'),
}


def allowed_path(filename):
    p = PurePosixPath(filename)
    if filename in ROOT_FILES or filename in DOCS:
        return True
    if '..' in p.parts or p.is_absolute():
        return False
    if len(p.parts) == 2 and p.parts[0] in {'erebus', 'scripts', 'tests'} and p.suffix == '.py':
        return True
    if len(p.parts) == 3 and p.parts[:2] == ('erebus', 'cooperative') and p.suffix == '.py':
        return True
    return len(p.parts) == 2 and p.parts[0] == 'configs' and p.suffix == '.yaml'


def inspect_file(filename, mode, content):
    """Return rule names only, never matched secret text."""
    issues = []
    if not allowed_path(filename):
        issues.append('outside_publication_allowlist')
    if mode not in {'100644', '100755'}:
        issues.append('symlink_or_nonregular_entry')
    if len(content) > 200_000:
        issues.append('oversized_source_file')
    try:
        value = content.decode('utf-8')
    except UnicodeDecodeError:
        return issues + ['non_utf8_content']
    if '\x00' in value:
        issues.append('binary_content')
    issues.extend(name for name, pattern in SECRET_PATTERNS.items() if pattern.search(value))
    return issues


def inspect_index(directory):
    """Read staged blobs, not working files that might differ from the commit."""
    directory = Path(directory)
    entries = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=directory)
    findings = []; count = 0; total = 0
    for entry in entries.split(b'\0'):
        if not entry:
            continue
        metadata, name = entry.split(b'\t', 1)
        mode, oid, stage = metadata.decode().split()
        filename = name.decode('utf-8'); count += 1
        content = subprocess.check_output(['git', 'cat-file', 'blob', oid], cwd=directory) if mode != '160000' else b''
        total += len(content)
        rules = inspect_file(filename, mode, content)
        if stage != '0':
            rules.append('unmerged_index_entry')
        if rules:
            findings.append({'file': filename, 'rules': rules})
    if not count:
        findings.append({'file': None, 'rules': ['empty_index']})
    return {'files_checked': count, 'total_bytes': total, 'findings': findings, 'passed': not findings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', default='.')
    args = parser.parse_args()
    report = inspect_index(args.directory)
    print(json.dumps(report, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
