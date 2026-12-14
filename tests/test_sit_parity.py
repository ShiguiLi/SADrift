"""Bitwise facade parity against hash-verified reconstructed historical imports."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch
from sadrift.sit import sample
from sadrift._sit_backend.algorithm import observation
from parity_fixture import Tiny, initial, cases
from sit_oracle import exact, inspect, Observed, raw_solver

ROOT=Path(__file__).resolve().parents[1]


class ParityTests(unittest.TestCase):
    def test_import_relocation_preserves_bytes_and_bitwise_trajectories(self):
        manifest=json.loads((ROOT/'provenance/frozen_sources.json').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            ref=Path(temporary)
            for record in manifest['files']:
                public=(ROOT/record['path']).read_bytes()
                self.assertEqual(hashlib.sha256(public).hexdigest(),record['public_sha256'])
                text=public.decode()
                for before,after in reversed(manifest['rewrites']):
                    text=text.replace(after,before)
                original=text.encode()
                self.assertEqual(hashlib.sha256(original).hexdigest(),record['original_sha256'])
                target=ref/record['original_path']
                # Historical SiT adapter was importable from its SiT working directory.
                if record['original_path'].startswith('SiT/'):
                    target=ref/record['original_path'].removeprefix('SiT/')
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(original)
            source=(Path(observation.__file__)).read_text()
            cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef))
            # AST dumps change across Python releases (3.12 adds type_params).
            # Hash the exact extracted source so the check is version-independent.
            cls_source=ast.get_source_segment(source,cls)
            self.assertEqual(hashlib.sha256(cls_source.encode()).hexdigest(),
                manifest['observation_tap_class_source_sha256'])
            # Only the exact observation class is needed; no archived variant is shipped.
            (ref/'sadrift/gp_sampling.py').write_text(cls_source+'\n')
            output=ref/'reference.pt'
            subprocess.run([sys.executable,str(ROOT/'tests/_reference_worker.py'),
                '--reference-root',str(ref),'--output',str(output)],check=True,capture_output=True,text=True)
            expected=torch.load(output,weights_only=True)
            for key,nodes,use_ou,strength,_ in cases():
                model=Tiny().eval()
                z,labels=initial()
                trace=[]
                before=torch.get_rng_state().clone()
                actual=sample(model,z,labels,nodes=nodes,use_ou=use_ou,strength=strength,trace=trace)
                self.assertTrue(torch.equal(actual.latents,expected[key]['latent']),key)
                self.assertTrue(exact(trace,expected[key]['trace']),key)
                self.assertTrue(exact(model.queries,expected[key]['queries']),key)
                self.assertEqual(actual.paired_cfg_nfe,expected[key]['calls'])
                self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_all_measured_stage_cases_against_independent_oracles(self):
        from sadrift._sit_backend.algorithm.ps_registry import METHODS
        from sadrift._sit_backend.algorithm.ps_sampling import RecipeSampler,integrate
        for method in METHODS:
            for nodes in (5,20):
                z,labels=initial()
                observed=Observed(Tiny().eval())
                sampler=RecipeSampler(observed,method)
                audit=[]
                result,calls=integrate(sampler,z,labels,nodes,audit=audit)
                self.assertEqual(calls,2*(nodes-1))
                self.assertTrue(bool(torch.isfinite(result).all()))
                report=inspect(observed,sampler,audit)
                self.assertTrue(report['independent_equations'])
                self.assertTrue(report['feature_oracle'])

    def test_zero_public_bypass_and_noise_off(self):
        for nodes in (5,20):
            z,labels=initial()
            native=raw_solver(Tiny().eval(),z,labels,nodes)
            for use_ou in (False,True):
                result=sample(Tiny().eval(),z,labels,nodes=nodes,use_ou=use_ou,strength=0)
                self.assertTrue(torch.equal(result.latents,native))
                self.assertEqual(result.gaussian_draws,0)
                self.assertIsNone(result.algorithm_stream_seed)
            a=sample(Tiny().eval(),z,labels,nodes=nodes)
            b=sample(Tiny().eval(),z,labels,nodes=nodes,use_ou=False)
            self.assertTrue(torch.equal(a.latents,b.latents))

    def test_public_interface_has_no_archived_variant_option(self):
        import inspect as signatures
        parameters=signatures.signature(sample).parameters
        self.assertIn('use_ou',parameters)
        self.assertNotIn('method',parameters)
        z,labels=initial()
        with self.assertRaises(TypeError):
            sample(Tiny().eval(),z,labels,method='archived')

