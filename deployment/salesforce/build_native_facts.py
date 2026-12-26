"""Generate deployable Salesforce historical facts, without modifying experimental reports."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / 'deployment/salesforce/force-app/main/default/staticresources/SmartSalesMeasuredFacts.resource'


def build_facts():
    independent = json.loads((ROOT / 'deployment/validation/contextual/independent_simulation.json').read_text())
    bench = json.loads((ROOT / 'experiments/optimization/results/comparison_v4_30000/comparison.json').read_text())
    return {
        'independent': (f"Independent simulation ({independent['episodes']} episodes): PPO {independent['ppo']['conversion_rate']}%, "
                        f"rule-based {independent['rule']['conversion_rate']}% simulated conversion."),
        'benchmark': 'Controlled benchmark (simulated conversion mean, fresh initialization): ' + ', '.join(
            f"{r['algorithm']} {r['conversion_mean']:.2f}%" for r in bench['comparison']),
    }


if __name__ == '__main__':
    TARGET.write_text(json.dumps(build_facts(), indent=2) + '\n', encoding='utf-8')
