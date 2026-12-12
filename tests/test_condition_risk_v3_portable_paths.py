"""Portable fact relocation known-answer checks; no model fitting or network."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.condition_risk_v3.portable_paths import EngineeringFactsResolver


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PortableFactsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / 'DATA'
        self.dataset.mkdir()
        self.release = self.dataset / '发布文件校验.json'
        self.release.write_bytes(b'{"frozen":true}\n')
        self.facts = self.root / 'engineering_facts' / '001' / 'common_facts.json'
        self.facts.parent.mkdir(parents=True)
        self.facts.write_bytes(b'{"original_facts":true}\n')
        self.row = {'trial_id': 'TEST_A', 'review_directory': r'E:\poppy11\DATA\archive\015'}
        self.payload = {'schema': 'portable-engineering-facts-v1',
                        'dataset_release_sha256': digest(self.release),
                        'entries': {'TEST_A': {
                            'original_review_directory': self.row['review_directory'],
                            'facts_relative_path': 'engineering_facts/001/common_facts.json',
                            'sha256': digest(self.facts)}}}
        self.manifest = self.root / 'portable_engineering_facts.json'
        self.write_manifest()

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.payload), encoding='utf-8')
        return digest(self.manifest)

    def resolver(self):
        return EngineeringFactsResolver(self.dataset, self.manifest, digest(self.manifest))

    def test_posix_mapping_resolves_original_windows_row_without_mutation(self):
        original = copy.deepcopy(self.row)
        source_index = json.dumps(self.row).encode()
        index_path = self.dataset / 'frozen_index.jsonl'
        index_path.write_bytes(source_index)
        before = digest(index_path)
        resolver = self.resolver()
        self.assertEqual(resolver.resolve(self.row), self.facts.resolve())
        self.assertEqual(self.row, original)
        self.assertEqual(digest(index_path), before)
        self.assertEqual(resolver.manifest_sha256, digest(self.manifest))

    def test_relative_manifest_is_resolved_from_dataset_directory(self):
        resolver = EngineeringFactsResolver(self.dataset, '../portable_engineering_facts.json', digest(self.manifest))
        self.assertEqual(resolver.manifest_path, self.manifest.resolve())
        self.assertEqual(resolver.resolve(self.row), self.facts.resolve())

    def test_missing_pin_and_orphan_pin_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'pinned SHA256'):
            EngineeringFactsResolver(self.dataset, self.manifest)
        with self.assertRaisesRegex(ValueError, 'without a manifest path'):
            EngineeringFactsResolver(self.dataset, manifest_sha256=digest(self.manifest))

    def test_manifest_tamper_and_wrong_release_are_rejected(self):
        pin = digest(self.manifest)
        self.manifest.write_bytes(self.manifest.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'manifest fingerprint'):
            EngineeringFactsResolver(self.dataset, self.manifest, pin)
        self.payload['dataset_release_sha256'] = '0' * 64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'another dataset release'):
            self.resolver()

    def test_paths_cannot_escape_root_or_use_windows_absolute_syntax(self):
        for invalid in ('../outside.json', '/tmp/outside.json', r'C:\outside.json',
                        'engineering_facts/../outside.json', './engineering_facts/a.json',
                        'engineering_facts//a.json', 'https://example.invalid/a.json'):
            self.payload['entries']['TEST_A']['facts_relative_path'] = invalid
            self.write_manifest()
            with self.subTest(path=invalid), self.assertRaises(ValueError): self.resolver()

    def test_missing_trial_and_wrong_original_path_do_not_fallback(self):
        resolver = self.resolver()
        with self.assertRaisesRegex(ValueError, 'no portable engineering facts'):
            resolver.resolve({**self.row, 'trial_id': 'MISSING'})
        with self.assertRaisesRegex(ValueError, 'original review directory mismatch'):
            resolver.resolve({**self.row, 'review_directory': r'E:\a_different_archive'})

    def test_fact_tamper_and_missing_copy_are_rejected_without_legacy_fallback(self):
        resolver = self.resolver()
        self.facts.write_bytes(b'{"changed":true}')
        with self.assertRaisesRegex(ValueError, 'facts fingerprint mismatch'):
            resolver.resolve(self.row)
        self.facts.unlink()
        with self.assertRaises(FileNotFoundError): resolver.resolve(self.row)

    def test_no_manifest_keeps_legacy_resolution(self):
        row = {'review_directory': str(self.root / 'legacy')}
        self.assertEqual(EngineeringFactsResolver(self.dataset).resolve(row),
                         (self.root / 'legacy' / '共同工程事实.json').resolve())


if __name__ == '__main__':
    unittest.main()
