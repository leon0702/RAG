import unittest

from advanced_rag.diagnose_vision import classify


class DiagnosticClassificationTests(unittest.TestCase):
    def test_valid_unclear_json_stays_distinct_from_bad_json(self):
        response = {'message': {'content': '{"status":"unclear","observation":"Left","uncertain":[]}'}}
        self.assertEqual(classify(response, 'schema')[0], 'model_unclear')
        self.assertEqual(classify(response, 'free')[0], 'free_output')
        self.assertEqual(classify({'message': {'content': '{'}}, 'schema')[0], 'invalid_json')

    def test_output_limit_precedes_parse_error(self):
        text = 'cannot find the direction' * 4
        result = classify({'message': {'content': text}, 'done_reason': 'length'}, 'schema')
        self.assertEqual(result, ('output_truncated', True))
        self.assertEqual(classify({'message': {'content': 3}}, 'schema')[0], 'missing_output')
