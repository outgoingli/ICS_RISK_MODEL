"""Pinned, read-only relocation of archived per-trial engineering facts.

Frozen source indexes retain their original Windows paths byte for byte. An
additional manifest maps a trial ID and its exact original review directory to
a portable packaged copy with the same SHA256. It never synthesizes missing
facts, edits source metadata, or falls back when a supplied map is invalid.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _digest(value, name):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-fA-F]{64}', value) is None:
        raise ValueError(name + ' must be a SHA256 hexadecimal string')
    return value.lower()


class EngineeringFactsResolver:
    """Resolve and verify source facts without changing their frozen index.

    ``manifest_path`` is resolved from ``dataset_dir`` if relative. Fact paths
    in that manifest are POSIX relative paths from the manifest's own parent.
    Supplying a map requires its externally pinned digest; both the map and
    the unchanged dataset release manifest are authenticated before use.
    """
    def __init__(self, dataset_dir, manifest_path=None, manifest_sha256=None):
        self.dataset_dir = Path(dataset_dir).resolve()
        self.manifest_path = None
        self.manifest_sha256 = None
        self._entries = None
        if manifest_path is None:
            if manifest_sha256 is not None:
                raise ValueError('engineering manifest SHA supplied without a manifest path')
            return
        if manifest_sha256 is None:
            raise ValueError('portable engineering manifest requires a pinned SHA256')
        expected = _digest(manifest_sha256, 'engineering manifest SHA256')
        path = Path(manifest_path)
        if not path.is_absolute():
            path = self.dataset_dir / path
        path = path.resolve()
        actual = _sha(path)
        if actual != expected:
            raise ValueError('portable engineering manifest fingerprint mismatch')
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
        if payload.get('schema') != 'portable-engineering-facts-v1':
            raise ValueError('unsupported portable engineering manifest schema')
        release_expected = _digest(payload.get('dataset_release_sha256'), 'dataset release SHA256')
        if _sha(self.dataset_dir / '发布文件校验.json') != release_expected:
            raise ValueError('portable engineering manifest is bound to another dataset release')
        entries = payload.get('entries')
        if not isinstance(entries, dict) or not entries:
            raise ValueError('portable engineering manifest requires nonempty trial entries')
        self.manifest_path, self.manifest_sha256 = path, actual
        self._entries = entries
        # Validate all declared paths, including audit-only rows, before using
        # any trial. File bytes are authenticated again on each resolution.
        for trial_id, entry in entries.items():
            if not isinstance(trial_id, str) or not trial_id or not isinstance(entry, dict):
                raise ValueError('portable engineering entries require nonempty trial IDs')
            if not isinstance(entry.get('original_review_directory'), str) or not entry['original_review_directory']:
                raise ValueError('portable engineering entry lacks original review directory')
            _digest(entry.get('sha256'), 'engineering facts SHA256')
            self._portable_path(entry.get('facts_relative_path'))

    def _portable_path(self, relative):
        if (not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative
                or any(part in ('', '.', '..') for part in relative.split('/'))):
            raise ValueError('engineering fact path must be a contained POSIX relative path')
        posix = PurePosixPath(relative)
        if posix.is_absolute():
            raise ValueError('engineering fact path must be relative')
        root = self.manifest_path.parent.resolve()
        path = root.joinpath(*posix.parts).resolve()
        if not path.is_relative_to(root):
            raise ValueError('engineering fact path escapes portable package root')
        return path

    def resolve(self, row):
        if self._entries is None:
            return (Path(row['review_directory']) / '共同工程事实.json').resolve()
        trial_id = row.get('trial_id')
        if trial_id not in self._entries:
            raise ValueError('trial has no portable engineering facts mapping: ' + str(trial_id))
        entry = self._entries[trial_id]
        if row.get('review_directory') != entry['original_review_directory']:
            raise ValueError('portable facts mapping original review directory mismatch: ' + str(trial_id))
        path = self._portable_path(entry['facts_relative_path'])
        if _sha(path) != entry['sha256'].lower():
            raise ValueError('portable engineering facts fingerprint mismatch: ' + str(trial_id))
        return path
