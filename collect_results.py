from pathlib import Path
import csv

root = Path('experiment_results')
output = Path('report_results.txt')
methods = ['scratch', 'imagenet', 'simclr']
percentages = [25, 50, 75, 100]

if not root.is_dir():
    raise SystemExit('experiment_results directory not found')

with output.open('w', encoding='utf-8') as f:
    def write(text):
        f.write(str(text) + '\n')

    def include(path):
        write('\n' + str(path))
        write('-' * 80)
        if path.is_file():
            write(path.read_text(encoding='utf-8'))
        else:
            write('MISSING')

    write('EUROSAT EXPERIMENT REPORT DATA')
    for summary in sorted(root.glob('summary_*.csv')):
        include(summary)
        scope = summary.stem.removeprefix('summary_')
        with summary.open(newline='') as s:
            rows = list(csv.DictReader(s))
        completed = {(r['method'], int(r['percentage'])) for r in rows}
        write(f'Completed evaluations ({scope}): {len(completed)}/12')
        for method in methods:
            for percent in percentages:
                if (method, percent) not in completed:
                    write(f'Missing evaluation: {method} {percent}%')

    if not list(root.glob('summary_*.csv')):
        write('MISSING: evaluation summary CSV')

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name.startswith('pretrain_'):
            include(folder / 'pretraining.csv')
        elif folder.name.startswith(('scratch_', 'imagenet_', 'simclr_')):
            for name in ['history.csv', 'training_seconds.txt', 'classification_report.txt', 'confusion_matrix.csv']:
                include(folder / name)

    write('\nIMPLEMENTATION SOURCE CODE')
    for name in ['dataset_loader.py', 'model.py', 'simclr_model.py', 'simclr_loss.py', 'train.py', 'evaluate.py']:
        include(Path(name))

    write('\nTIMING NOTE: SimCLR training_seconds may include pretraining if the backbone was not already cached.')

print(f'Report data saved to {output.resolve()}')
