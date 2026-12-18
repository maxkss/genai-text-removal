"""Execute embedded notebook cells locally; excludes apt/pip and Colab download UI.

Requires the project dependencies plus pandas, nbformat and IPython already installed.
This is CPU validation, not a claim of Colab or GPU execution.
"""

import argparse
import ast
import json
import re
from pathlib import Path
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pretrained', 'train'])
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--torch-cache', type=Path)
    args = parser.parse_args()
    if args.bundle:
        args.bundle = args.bundle.resolve()
    if args.torch_cache:
        args.torch_cache = args.torch_cache.resolve()
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    import matplotlib

    matplotlib.use('Agg')
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(root / 'notebooks/assignment.ipynb', as_version=4)
    nbformat.validate(notebook)
    work = Path(tempfile.mkdtemp(prefix=f'colab-audit-{args.mode}-'))
    shell = InteractiveShell.instance()
    started = time.monotonic()
    executed = []
    replay = {}
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        source = cell.source
        if source.startswith('%%writefile '):
            filename, body = source.split('\n', 1)
            path = filename.split(' ', 1)[1]
            assert body.strip() == (root / path).read_text().strip(), path
        else:
            ast.parse(source)
        source = source.replace(
            "Path('/content/genai_text_removal')", f'Path({str(work)!r})'
        )
        if args.torch_cache:
            source = source.replace(
                "str(WORK / '.cache/torch')", repr(str(args.torch_cache.resolve()))
            )
        if source.startswith("command('apt-get'"):
            tree = ast.parse(source)
            skipped = set()
            for statement in tree.body:
                if (
                    isinstance(statement, ast.Expr)
                    and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Name)
                    and statement.value.func.id == 'command'
                ):
                    skipped.update(range(statement.lineno, statement.end_lineno + 1))
            source = '\n'.join(
                line
                for number, line in enumerate(source.splitlines(), 1)
                if number not in skipped
            )
            # All packages/fonts must be installed beforehand. No package install simulation.
        if source.startswith("ACTION = 'pretrained'"):
            if args.mode == 'train':
                source = source.replace(
                    "ACTION = 'pretrained'", "ACTION = 'train'"
                ).replace("TRAIN_MODE = 'pilot'", "TRAIN_MODE = 'smoke'")
            if args.bundle:
                source = source.replace(
                    "'/content/a6000_pretrained_test.zip'",
                    repr(str(args.bundle.resolve())),
                )
        source = source.replace(
            "DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'", "DEVICE = 'cpu'"
        )
        source = re.sub(
            r'from google\.colab import files\s+files\.download\(str\(archive\)\)',
            'assert archive.is_file()',
            source,
        )
        # Keep rendered figures in files without flooding terminal output.
        source = source.replace(
            'from IPython.display import display, Image as DisplayImage',
            'from IPython.display import Image as DisplayImage\ndef display(value): pass',
        )
        source = source.replace('plt.show()', 'plt.close(fig)')
        print('Executing', cell.id, flush=True)
        result = shell.run_cell(source)
        if not result.success:
            raise RuntimeError(
                f'Notebook cell failed: {cell.id}'
            ) from result.error_in_exec
        executed.append(cell.id)
        if (
            "from text_removal.data import prepare, validate, sha" in source
            and args.mode == 'pretrained'
        ):
            shell.run_cell(
                "def forbidden(*args, **kwargs): raise AssertionError('Pretrained attempted training or data generation')\nrun = prepare = validate = forbidden"
            )
        if "# 같은 seed에서 초기 생성기" in source:
            assert shell.run_cell(
                source
            ).success  # Completed training must be reusable.
        if source.startswith('df, table, metric_names = completed_test_results()'):
            replay[cell.id] = source
    ns = shell.user_ns
    # Downstream cells must work independently of variables left by prior cells.
    for source in replay.values():
        for name in ('df', 'table', 'baseline', 'metric_names'):
            ns.pop(name, None)
        assert shell.run_cell(source).success
    # Mode/settings tampering must block reuse of old evaluation artifacts.
    ns['settings']['seeds'].append(999)
    try:
        ns['completed_test_results']()
    except RuntimeError:
        pass
    else:
        raise AssertionError('Stale results accepted after settings change')
    ns['settings']['seeds'].pop()
    # A failed evaluation cannot be exported merely because an old CSV exists.
    marker = ns['OUT'] / 'evaluation_complete.json'
    saved = marker.read_bytes()
    marker.unlink()
    try:
        ns['completed_test_results']()
    except RuntimeError:
        pass
    else:
        raise AssertionError('Incomplete evaluation accepted')
    marker.write_bytes(saved)
    frame, _, _ = ns['completed_test_results']()
    for filename in (
        'data_distribution.png',
        'data_examples.png',
        'learning_curves.png',
        'condition_metrics.png',
        'improvement_distribution.png',
        'per_image_comparison.png',
        'detail_comparison.png',
        'selected_models.csv',
        'interpretation.md',
    ):
        assert (ns['OUT'] / filename).stat().st_size > 0, filename
    report = dict(
        mode=args.mode,
        device='cpu',
        colab_execution=False,
        passed=True,
        work=str(work),
        rows=len(frame),
        seconds=time.monotonic() - started,
        notebook_sha256=ns['sha'](root / 'notebooks/assignment.ipynb'),
        executed_cells=executed,
        exclusions=['apt/pip installation', 'Colab UI', 'GPU', 'pilot/full training'],
        checks=[
            'embedded sources equal repository',
            'all code cells executed with IPython',
            'completed training rerun',
            'independent summary/image/export cells',
            'changed settings rejected',
            'incomplete evaluation rejected',
        ],
    )
    if args.mode == 'pretrained':
        import pandas as pd

        reference = pd.read_csv(root / 'results/full/test/per_sample.csv').set_index(
            ['id', 'method']
        )
        actual = frame.set_index(['id', 'method'])
        metrics = ns['metric_names']
        report['reference_max_absolute_deltas'] = (
            (actual[metrics] - reference[metrics]).abs().max().to_dict()
        )
    (root / f'results/colab_{args.mode}_validation.json').write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
