import json
from pipeline import RAGPipeline

p = RAGPipeline()
p.initialize()
res = p.query('who is einstein', enable_cache=False)

print('Answer:', res.get('answer'))
print('Validated:', res.get('validation', {}).get('validated'))
print('Reason:', res.get('validation', {}).get('reason'))
print('Confidence:', res.get('confidence'))

if res.get('nli_result'):
    print('NLI:', res['nli_result'])

print('Top chunks:')
for c in res.get('retrieved_chunks', [])[:3]:
    print(f"  [{c['confidence_score']:.3f}] {c['doc_title']}")
