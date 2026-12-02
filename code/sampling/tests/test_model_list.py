import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from collect_models import model_ids

class ModelListTests(unittest.TestCase):
    def env(self, data, code=200):
        return dict(http_status=code, body=json.dumps(data))

    def test_standard_and_gateway_wrappers(self):
        variants = [dict(data=[dict(id='deepseek-flash')]),
                    dict(models=['deepseek-flash']),
                    dict(data=dict(models=[dict(id='deepseek-flash')])),
                    ['deepseek-flash']]
        for data in variants:
            with self.subTest(data=data):
                self.assertEqual(model_ids(self.env(data)), ['deepseek-flash'])

    def test_error_without_data_is_informative_and_private(self):
        for code in (200, 401):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, 'gateway returned an error') as error:
                model_ids(self.env(dict(error={'message': 'PRIVATE'}), code))
            self.assertNotIn('PRIVATE', str(error.exception))

    def test_unrecognized_structure_and_bad_entries(self):
        with self.assertRaisesRegex(ValueError, 'top-level fields: message'):
            model_ids(self.env(dict(message='PRIVATE')))
        with self.assertRaisesRegex(ValueError, 'without a valid id'):
            model_ids(self.env(dict(data=[dict(name='ambiguous')])) )

    def test_non_json_and_empty_list(self):
        with self.assertRaisesRegex(ValueError, 'did not return JSON'):
            model_ids(dict(http_status=502, body='<html>PRIVATE</html>'))
        self.assertEqual(model_ids(self.env(dict(data=[]))), [])
