"""Publication checks use generated fake strings, never real credentials/data."""
from pathlib import Path
import runpy
import subprocess
import pytest

checker = runpy.run_path(str(Path(__file__).parents[1]/'scripts/check_repository.py'))


@pytest.mark.parametrize('filename', ['data/manifest.jsonl', 'artifacts/model.pt', 'docs/work-log/note.md', '.env', 'private.py', 'configs/credentials.json'])
def test_publication_allowlist_rejects_assets_and_private_records(filename):
    assert not checker['allowed_path'](filename)


@pytest.mark.parametrize('content,rule', [
    ('ghp_'+'a'*36, 'github_token'),
    ('-----BEGIN '+'PRIVATE KEY-----', 'private_key'),
    ('AKIA'+'A'*16, 'aws_access_key'),
    ('password'+' = '+repr('fake-password'), 'credential_assignment'),
    ('https'+'://'+'user'+chr(58)+'fake-password'+chr(64)+'example.invalid', 'url_credentials'),
    ('/home/'+'example-user/private', 'machine_home_path'),
])
def test_scanner_flags_sensitive_formats_without_echoing_values(content,rule):
    rules = checker['inspect_file']('erebus/example.py','100644',content.encode())
    assert rule in rules and content not in rules


def test_scanner_rejects_symlinks_and_binary_content():
    assert 'symlink_or_nonregular_entry' in checker['inspect_file']('erebus/example.py','120000',b'outside')
    assert 'binary_content' in checker['inspect_file']('erebus/example.py','100644',b'\0')
    assert 'non_utf8_content' in checker['inspect_file']('erebus/example.py','100644',b'\xff')
    assert checker['inspect_file']('erebus/example.py','100644',b'"""Example module."""\n') == []


def test_checker_reads_staged_blob_instead_of_changed_working_file(tmp_path):
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    p=tmp_path/'README.md';p.write_text('ghp_'+'a'*36)
    subprocess.run(['git','add','README.md'],cwd=tmp_path,check=True)
    p.write_text('Clean working copy does not sanitize a staged secret.\n')
    result=checker['inspect_index'](tmp_path)
    assert not result['passed'] and result['findings']==[{'file':'README.md','rules':['github_token']}]
