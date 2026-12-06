import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from advanced_rag.agent import DocumentTools, OllamaChat, run_agent, run_baseline
from advanced_rag.core import parse_markdown
from advanced_rag.evaluation import evaluation_row
from advanced_rag.ragas_eval import score_row


def message(content='', calls=None):
    m = {'role':'assistant','content':content}
    if calls is not None:
        m['tool_calls'] = calls
    return m


def call(name, arguments):
    return {'function':{'name':name,'arguments':arguments}}


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def chat(self, messages, tools):
        self.messages.append(list(messages))
        reply = next(self.responses)
        return reply(messages) if callable(reply) else reply


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/'manual.md'
        self.path.write_text('# 1 Pump\n\nAX-17 此設備參見第 2.1 節。\n\n'
                             '## 2.1 Limits\n\nMaximum pressure is 8 bar.\n\n'
                             '![unread drawing](figure.png)\n',encoding='utf-8')
        self.chunks = parse_markdown(self.path, max_tokens=500)
        self.tools = DocumentTools(self.chunks)
        self.pressure = next(c for c in self.chunks if '8 bar' in c.text)

    def final(self, ids=None, status='answered'):
        return message(json.dumps({'status':status, 'answer':'最大壓力為 8 bar。',
                                   'citations':ids if ids is not None else [self.pressure.id]}))

    def test_search_then_read_reference_then_answer(self):
        model = ScriptedModel([
            message(calls=[call('search_documents',{'query':'此設備','k':1})]),
            message(calls=[call('read_section',{'source':str(self.path),'section':'2.1'})]),
            self.final()])
        result = run_agent('此設備壓力上限？',self.tools,model)
        self.assertEqual(result['status'],'answered')
        self.assertEqual(result['stats']['tool_calls'],2)
        self.assertEqual(result['trace'][1]['tool'],'read_section')
        self.assertIn(self.pressure.id,result['citations'])
        row = evaluation_row(result,'Maximum pressure is 8 bar.')
        self.assertTrue(any('8 bar' in c for c in row['retrieved_contexts']))

    def test_unread_citation_rejected(self):
        result = run_agent('pressure?',self.tools,ScriptedModel([self.final()]))
        self.assertEqual(result['status'],'execution_error')

    def test_image_only_evidence_cannot_count_as_answer(self):
        image = next(c for c in self.chunks if c.kind=='image')
        model = ScriptedModel([message(calls=[call('search_documents',{'query':'unread drawing'})]),
                               self.final([image.id])])
        self.assertEqual(run_agent('drawing?',self.tools,model)['status'],'execution_error')

    def test_no_answer_is_valid(self):
        model = ScriptedModel([self.final([],status='insufficient_evidence')])
        result = run_agent('unknown?',self.tools,model)
        self.assertEqual(result['status'],'insufficient_evidence')
        with self.assertRaises(ValueError):
            evaluation_row(result,'reference')

    def test_step_and_call_budgets(self):
        request = message(calls=[call('search_documents',{'query':'pressure'})])
        self.assertEqual(run_agent('pressure',self.tools,ScriptedModel([request]),max_steps=1)['status'],
                         'budget_exhausted')
        many = message(calls=[call('search_documents',{'query':'a'}),call('search_documents',{'query':'b'})])
        result = run_agent('pressure',self.tools,ScriptedModel([many]),max_tool_calls=1)
        self.assertEqual(result['stats']['tool_calls'],1)
        self.assertEqual(result['status'],'budget_exhausted')

    def test_total_context_budget(self):
        request = message(calls=[call('search_documents',{'query':'pressure'})])
        result = run_agent('pressure',self.tools,ScriptedModel([request]),max_context_chars=1)
        self.assertEqual(result['status'],'budget_exhausted')
        self.assertEqual(result['evidence'],[])

    def test_duplicate_not_executed_again(self):
        request = message(calls=[call('search_documents',{'query':'pressure'})])
        model = ScriptedModel([request,request,self.final()])
        result = run_agent('pressure',self.tools,model)
        self.assertEqual(result['status'],'answered')
        self.assertIn('duplicate_call',result['trace'][1]['error'])

    def test_unknown_tool_and_bad_arguments(self):
        for name,args in [('search_graph',{}),('read_section',{'source':'/etc/passwd','section':'2'}),
                          ('search_documents',{'query':'a','k':True})]:
            model = ScriptedModel([message(calls=[call(name,args)]),self.final([],status='unsupported')])
            result = run_agent('test',self.tools,model)
            self.assertEqual(result['status'],'unsupported')
            self.assertFalse(result['evidence'])

    def test_model_transport_error_is_not_success(self):
        class Broken:
            def chat(self,*args):
                raise OSError('connection refused')
        result = run_agent('pressure',self.tools,Broken())
        self.assertEqual(result['status'],'execution_error')

    def test_empty_answer_rejected(self):
        m = message(json.dumps({'status':'insufficient_evidence','answer':'','citations':[]}))
        self.assertEqual(run_agent('q',self.tools,ScriptedModel([m]))['status'],'execution_error')

    def test_baseline_supplies_evidence(self):
        def answer(messages):
            self.assertIn('8 bar',messages[-1]['content'])
            return self.final()
        result = run_baseline('maximum pressure',self.tools,ScriptedModel([answer]))
        self.assertEqual(result['status'],'answered')

    def test_ollama_payload_and_response(self):
        class Response:
            def __enter__(self):
                return self
            def __exit__(self,*args):
                pass
            def read(self):
                return json.dumps({'message':message('hello')}).encode()
        with patch('advanced_rag.agent.urlopen', return_value=Response()) as transport:
            answer = OllamaChat().chat([{'role':'user','content':'hello'}],self.tools.schemas)
            body = json.loads(transport.call_args.args[0].data)
            self.assertFalse(body['stream'])
            self.assertEqual(len(body['tools']),2)
            self.assertEqual(answer['content'],'hello')

    def test_ragas_adapter_routes_metric_fields(self):
        class Metric:
            def __init__(self, keys):
                self.keys = keys
            async def ascore(self,**kwargs):
                if set(kwargs) != self.keys:
                    raise ValueError('wrong fields')
                class Score:
                    value = .75
                return Score()
        row = {'user_input':'q','response':'a','reference':'r','retrieved_contexts':['context']}
        metrics = {'context_precision':Metric({'user_input','reference','retrieved_contexts'}),
                   'faithfulness':Metric({'user_input','response','retrieved_contexts'}),
                   'factual_correctness':Metric({'response','reference'})}
        self.assertEqual(asyncio.run(score_row(row,metrics))['faithfulness'],.75)


if __name__ == '__main__':
    unittest.main()
