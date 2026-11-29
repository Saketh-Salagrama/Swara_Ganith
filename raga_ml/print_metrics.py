"""Print the model metrics as plain tables in the terminal:  python print_metrics.py"""
import json
R = json.load(open('results.json'))
def table(title, rows, head):
    print('\n' + title); w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    line = lambda r: '  '.join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r))
    print(line(head)); print('-' * (sum(w) + 2 * (len(w) - 1)))
    for r in rows: print(line(r))
pc = lambda x: f'{x*100:.1f}%'
table('SA DETECTION (accuracy)', [[k, pc(v['testA'][0]), pc(v['testB'][0])] for k, v in R['sa'].items()], ['Method', 'Test A', 'Test B'])
table('RAGA GIVEN TRUE SA', [[k, pc(v['testA']['acc'][0]), f"{v['testA']['f1']:.2f}", pc(v['testB']['acc'][0]), f"{v['testB']['f1']:.2f}"] for k, v in R['raga_oracle'].items()], ['Method', 'A acc', 'A F1', 'B acc', 'B F1'])
rows = [[k, pc(v['testA']['acc'][0]), f"{v['testA']['precision']:.2f}", f"{v['testA']['recall']:.2f}", f"{v['testA']['f1']:.2f}", pc(v['testB']['acc'][0]), f"{v['testB']['f1']:.2f}"] for k, v in R['pipeline'].items()]
rows.append(['Deployed in web page (60-tree)'] + [pc(R['deployed']['testA']['acc'][0]), f"{R['deployed']['testA']['precision']:.2f}", f"{R['deployed']['testA']['recall']:.2f}", f"{R['deployed']['testA']['f1']:.2f}", pc(R['deployed']['testB']['acc'][0]), f"{R['deployed']['testB']['f1']:.2f}"])
table('END TO END, SA UNKNOWN (A = same distribution, B = harder; P/R/F1 are macro averages)', rows, ['Pipeline', 'A acc', 'A prec', 'A rec', 'A F1', 'B acc', 'B F1'])
print(f"\nCalibration error (ECE): {R['ece']:.3f}   |   chance level: 3.3% (30 ragas)")
