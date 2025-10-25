#!/usr/bin/env python3
"""
DynaLearn Colab-Readiness QA Script
Verifies implementation against items 0-6 and ensures repo is ready for Google Colab.
"""

import os
import sys
import json
import yaml
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any

# Colors for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'

class QAChecker:
    def __init__(self):
        self.root = Path.cwd()
        self.checks = []
        self.failures = []
        self.warnings = []
        
    def log(self, msg: str, level: str = "INFO"):
        prefix = {
            "PASS": f"{Colors.GREEN}[PASS]{Colors.RESET}",
            "FAIL": f"{Colors.RED}[FAIL]{Colors.RESET}",
            "WARN": f"{Colors.YELLOW}[WARN]{Colors.RESET}",
            "INFO": f"{Colors.BLUE}[INFO]{Colors.RESET}",
        }
        # Handle Windows encoding issues
        try:
            print(f"{prefix.get(level, '')} {msg}")
        except UnicodeEncodeError:
            print(f"{prefix.get(level, '')} {msg}".encode('ascii', 'replace').decode('ascii'))
    
    def check(self, name: str, condition: bool, evidence: str = "", critical: bool = True):
        """Record a check result"""
        self.checks.append({
            "name": name,
            "passed": condition,
            "evidence": evidence,
            "critical": critical
        })
        
        if condition:
            self.log(f"{name}: {evidence}", "PASS")
        else:
            self.log(f"{name}: {evidence}", "FAIL" if critical else "WARN")
            if critical:
                self.failures.append(f"{name}: {evidence}")
            else:
                self.warnings.append(f"{name}: {evidence}")
    
    def run_all_checks(self):
        """Execute all QA checks"""
        self.log("=" * 80, "INFO")
        self.log("DynaLearn Colab-Readiness QA", "INFO")
        self.log("=" * 80, "INFO")
        
        # B) Static presence & schema checks
        self.log("\n[B] Static presence & schema checks", "INFO")
        self.check_file_presence()
        self.check_yaml_schemas()
        
        # C) Generate tiny QA configs
        self.log("\n[C] Generate tiny QA configs", "INFO")
        self.generate_qa_configs()
        
        # D) Run quick demos
        self.log("\n[D] Run quick demos", "INFO")
        eval_logs = self.run_demos()
        
        # E) Collect outputs (already done in run_demos)
        self.log("\n[E] Outputs collected", "INFO")
        
        # F) Verify metrics & behaviors
        self.log("\n[F] Verify metrics & behaviors", "INFO")
        self.verify_metrics(eval_logs)
        
        # G) Plotting check
        self.log("\n[G] Plotting check", "INFO")
        self.check_plotting(eval_logs)
        
        # H) Notebook & README sanity
        self.log("\n[H] Notebook & README sanity", "INFO")
        self.check_notebook_readme()
        
        # I) Final verdict
        self.log("\n[I] Final verdict", "INFO")
        self.generate_report()
        
        return len(self.failures) == 0
    
    def check_file_presence(self):
        """Check required files exist"""
        required_files = [
            "configs/qa_shared.yaml",
            "configs/qa_isolated.yaml",
            "src/dynalearn/envs/stream_text.py",
            "src/dynalearn/main.py",
            "src/dynalearn/brain/neurogenesis.py",
            "src/dynalearn/brain/prefrontal.py",
            "scripts/report_curves.py",
            "colab/DynaLearn_Colab_Starter.ipynb",
            "README.md",
        ]
        
        for file_path in required_files:
            full_path = self.root / file_path
            exists = full_path.exists()
            self.check(
                f"File exists: {file_path}",
                exists,
                f"Found at {full_path}" if exists else f"Missing: {full_path}",
                critical=True
            )
    
    def check_yaml_schemas(self):
        """Verify YAML configs have required keys"""
        configs = [
            ("configs/qa_shared.yaml", {
                "mode": "shared",
                "replay.hippo_priority": float,
                "memory.query_batch_size": int,
                "replay.hippo_k": int,
                "neurogenesis.add_threshold": float,
                "neurogenesis.prune_threshold": float,
                "neurogenesis.cooldown_steps": int,
                "prefrontal.ucb_c": float,
            }),
            ("configs/qa_isolated.yaml", {
                "mode": "isolated",
            }),
        ]
        
        for config_path, required_keys in configs:
            full_path = self.root / config_path
            if not full_path.exists():
                continue
                
            try:
                with open(full_path) as f:
                    config = yaml.safe_load(f)
                
                for key_path, expected_type in required_keys.items():
                    if expected_type == float or expected_type == int:
                        value = self._get_nested(config, key_path)
                        has_key = value is not None
                        self.check(
                            f"{config_path}: has key '{key_path}'",
                            has_key,
                            f"Value: {value}" if has_key else f"Missing key: {key_path}",
                            critical=True
                        )
                    else:
                        # String value check
                        value = self._get_nested(config, key_path)
                        matches = value == expected_type
                        self.check(
                            f"{config_path}: {key_path} = '{expected_type}'",
                            matches,
                            f"Value: {value}" if matches else f"Expected '{expected_type}', got '{value}'",
                            critical=True
                        )
            except Exception as e:
                self.check(
                    f"Parse {config_path}",
                    False,
                    f"Error: {str(e)}",
                    critical=True
                )
    
    def _get_nested(self, d: dict, key_path: str):
        """Get nested dictionary value using dot notation"""
        keys = key_path.split('.')
        value = d
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return None
        return value
    
    def generate_qa_configs(self):
        """Create tiny QA configs for local testing"""
        qa_configs = {
            "qa_shared_local.yaml": "configs/qa_shared.yaml",
            "qa_isolated_local.yaml": "configs/qa_isolated.yaml",
        }
        
        for local_name, source_name in qa_configs.items():
            source_path = self.root / source_name
            local_path = self.root / local_name
            
            if not source_path.exists():
                self.log(f"Skip generating {local_name} (source missing)", "WARN")
                continue
            
            try:
                with open(source_path) as f:
                    config = yaml.safe_load(f)
                
                # Override for quick local runs
                if 'train' not in config:
                    config['train'] = {}
                config['train']['steps_per_task'] = 30
                
                if 'replay' not in config:
                    config['replay'] = {}
                config['replay']['sample_size'] = 128
                config['replay']['hippo_priority'] = 0.62
                config['replay']['query_batch_size'] = 16
                config['replay']['hippo_k'] = 5
                
                with open(local_path, 'w') as f:
                    yaml.dump(config, f, default_flow_style=False)
                
                self.log(f"Generated {local_name}", "PASS")
            except Exception as e:
                self.log(f"Failed to generate {local_name}: {e}", "FAIL")
    
    def run_demos(self) -> Dict[str, Path]:
        """Run quick training demos and collect outputs"""
        demos = [
            ("shared_toy", "qa_shared_local.yaml", "toy_text", 300),
            ("shared_stream", "qa_shared_local.yaml", "stream_text", 600),  # Longer timeout for AG News download
            ("isolated_toy", "qa_isolated_local.yaml", "toy_text", 300),
        ]
        
        eval_logs = {}
        
        for name, config, tasks, timeout in demos:
            self.log(f"Running {name} ({tasks})...", "INFO")
            
            config_path = self.root / config
            if not config_path.exists():
                self.log(f"Config {config} missing, skipping {name}", "WARN")
                continue
            
            log_file = self.root / f"run_{name}.log"
            
            try:
                cmd = [
                    sys.executable, "-m", "dynalearn.main", "train",
                    "--config", str(config_path),
                    "--tasks", tasks
                ]
                
                with open(log_file, 'w') as f:
                    result = subprocess.run(
                        cmd,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=self.root,
                        timeout=timeout
                    )
                
                if result.returncode == 0:
                    # Find newest output
                    outputs_dir = self.root / "outputs"
                    if outputs_dir.exists():
                        runs = sorted(outputs_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
                        if runs:
                            eval_log = runs[0] / "eval_log.json"
                            if eval_log.exists():
                                dest = self.root / f"eval_{name}.json"
                                shutil.copy(eval_log, dest)
                                eval_logs[name] = dest
                                self.log(f"{name} completed, eval log saved", "PASS")
                            else:
                                self.log(f"{name} completed but no eval_log.json", "FAIL")
                        else:
                            self.log(f"{name} completed but no output dir", "FAIL")
                    else:
                        self.log(f"{name} completed but outputs/ missing", "FAIL")
                else:
                    self.log(f"{name} failed with exit code {result.returncode}", "FAIL")
                    
            except subprocess.TimeoutExpired:
                self.log(f"{name} timed out after {timeout}s", "FAIL")
            except Exception as e:
                self.log(f"{name} error: {str(e)}", "FAIL")
        
        return eval_logs
    
    def verify_metrics(self, eval_logs: Dict[str, Path]):
        """Verify metrics and behaviors in eval logs"""
        
        for name, log_path in eval_logs.items():
            if not log_path.exists():
                continue
            
            try:
                with open(log_path) as f:
                    data = json.load(f)
                
                # Extract stages from task_A, task_B, task_C format
                stages = []
                for key in sorted(data.keys()):
                    if key.startswith('task_'):
                        stage_data = data[key].copy()
                        stage_data['stage_idx'] = len(stages)
                        stages.append(stage_data)
                
                # Check 1: EWC penalty nonzero from stage 2+ (shared runs)
                if 'shared' in name:
                    stage2_plus = [s for s in stages if s.get('stage_idx', 0) >= 1]  # 0-indexed
                    if stage2_plus:
                        ewc_penalties = [s.get('ewc_penalty_mean', 0) for s in stage2_plus]
                        has_nonzero = any(p > 0 for p in ewc_penalties)
                        self.check(
                            f"{name}: EWC penalty nonzero (stage 2+)",
                            has_nonzero,
                            f"Penalties: {ewc_penalties}",
                            critical=True
                        )
                    else:
                        self.check(
                            f"{name}: EWC penalty check",
                            False,
                            "Not enough stages",
                            critical=False
                        )
                
                # Check 2: BWT/FWT present
                summary = data.get('summary', {})
                has_bwt = 'bwt' in summary
                has_fwt = 'fwt' in summary
                self.check(
                    f"{name}: BWT present",
                    has_bwt,
                    f"BWT: {summary.get('bwt', 'N/A')}",
                    critical=True
                )
                self.check(
                    f"{name}: FWT present",
                    has_fwt,
                    f"FWT: {summary.get('fwt', 'N/A')}",
                    critical=True
                )
                
                # Check 3: FAISS ratio within tolerance
                hippo_priority = 0.62  # from qa configs
                tolerance = 0.20
                
                faiss_ratios = []
                for stage in stages:
                    faiss_k = stage.get('replay_faiss_k', 0)
                    buffer_k = stage.get('replay_buffer_k', 0)
                    total = faiss_k + buffer_k
                    if total > 0:
                        ratio = faiss_k / total
                        faiss_ratios.append(ratio)
                        in_range = abs(ratio - hippo_priority) <= tolerance
                        self.check(
                            f"{name}: Stage {stage.get('stage_idx')} FAISS ratio",
                            in_range,
                            f"Ratio: {ratio:.3f}, target: {hippo_priority} ± {tolerance}",
                            critical=True
                        )
                
                # Check 4: PFC/UCB selection present (check for ucb_scores key)
                has_pfc_choice = any('ucb_scores' in s or 'pfc_choice' in s or 'selected_task' in s for s in stages)
                self.check(
                    f"{name}: PFC/UCB selection logged",
                    has_pfc_choice,
                    "Found PFC scheduling logs (ucb_scores)" if has_pfc_choice else "No PFC logs found",
                    critical=True
                )
                
                # Check 5: Neurogenesis utility present
                has_neuro = any('adapter_utilities' in s or 'adapters_added' in s for s in stages)
                self.check(
                    f"{name}: Neurogenesis utility logged",
                    has_neuro,
                    "Found neurogenesis logs" if has_neuro else "No neurogenesis logs found",
                    critical=True
                )
                
                # Check 6: stream_text indicates AG News
                if 'stream' in name:
                    # Check if AG News is mentioned in the log
                    log_file = self.root / f"run_{name}.log"
                    if log_file.exists():
                        with open(log_file) as f:
                            log_content = f.read()
                        has_ag_news = 'ag_news' in log_content.lower() or 'agnews' in log_content.lower()
                        self.check(
                            f"{name}: Uses AG News dataset",
                            has_ag_news,
                            "AG News referenced in logs" if has_ag_news else "No AG News reference (may be skipped if no internet)",
                            critical=False  # Not critical if no internet
                        )
                
            except Exception as e:
                self.log(f"Error verifying {name}: {str(e)}", "FAIL")
    
    def check_plotting(self, eval_logs: Dict[str, Path]):
        """Verify plotting script works"""
        if not eval_logs:
            self.log("No eval logs to plot", "WARN")
            return
        
        # Pick first available eval log
        log_path = next(iter(eval_logs.values()))
        
        try:
            cmd = [sys.executable, "scripts/report_curves.py", str(log_path)]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=self.root,
                timeout=60
            )
            
            if result.returncode == 0:
                # Check for generated plots
                reports_dir = self.root / "reports"
                if reports_dir.exists():
                    plots = list(reports_dir.glob("*.png"))
                    self.check(
                        "Plotting script execution",
                        len(plots) > 0,
                        f"Generated {len(plots)} plot(s): {[p.name for p in plots]}",
                        critical=True
                    )
                else:
                    self.check(
                        "Plotting script execution",
                        False,
                        "reports/ directory not found",
                        critical=True
                    )
            else:
                self.check(
                    "Plotting script execution",
                    False,
                    f"Exit code {result.returncode}: {result.stderr[:200]}",
                    critical=True
                )
        except Exception as e:
            self.check(
                "Plotting script execution",
                False,
                f"Error: {str(e)}",
                critical=True
            )
    
    def check_notebook_readme(self):
        """Verify notebook and README content"""
        
        # Check notebook
        notebook_path = self.root / "colab" / "DynaLearn_Colab_Starter.ipynb"
        if notebook_path.exists():
            try:
                with open(notebook_path) as f:
                    nb = json.load(f)
                
                nb_content = json.dumps(nb)
                has_pip_install = 'pip install -e' in nb_content
                has_train_cmd = 'dynalearn.main train' in nb_content or 'python -m dynalearn.main train' in nb_content
                
                self.check(
                    "Notebook: pip install -e .",
                    has_pip_install,
                    "Found pip install command" if has_pip_install else "Missing pip install",
                    critical=True
                )
                self.check(
                    "Notebook: training command",
                    has_train_cmd,
                    "Found training command" if has_train_cmd else "Missing training command",
                    critical=True
                )
            except Exception as e:
                self.log(f"Error checking notebook: {e}", "FAIL")
        
        # Check README
        readme_path = self.root / "README.md"
        if readme_path.exists():
            with open(readme_path) as f:
                readme = f.read().lower()
            
            required_sections = [
                ("modes", ["shared", "isolated"]),
                ("ag news", ["ag_news", "stream", "dataset"]),
                ("faiss", ["faiss", "hippo", "replay"]),
                ("ucb", ["ucb", "scheduling", "prefrontal"]),
                ("plot", ["plot", "curves", "visualization"]),
            ]
            
            for section_name, keywords in required_sections:
                has_section = any(kw in readme for kw in keywords)
                self.check(
                    f"README: {section_name} section",
                    has_section,
                    f"Found keywords: {[k for k in keywords if k in readme]}" if has_section else f"Missing keywords: {keywords}",
                    critical=False  # README is less critical
                )
    
    def generate_report(self):
        """Generate final markdown report"""
        
        passed = len(self.failures) == 0
        verdict = "PASS" if passed else "FAIL"
        
        report_lines = [
            "# DynaLearn Colab-Readiness QA Report",
            f"\n**Generated:** {datetime.now().isoformat()}",
            f"\n**Verdict:** {verdict}",
            "\n---\n",
            "\n## Summary\n",
            f"- **Total Checks:** {len(self.checks)}",
            f"- **Passed:** {sum(1 for c in self.checks if c['passed'])}",
            f"- **Failed:** {len(self.failures)}",
            f"- **Warnings:** {len(self.warnings)}",
            "\n## Detailed Results\n"
        ]
        
        for check in self.checks:
            status = "[PASS]" if check['passed'] else ("[FAIL]" if check['critical'] else "[WARN]")
            report_lines.append(f"\n### {check['name']}")
            report_lines.append(f"**Status:** {status}")
            report_lines.append(f"**Evidence:** {check['evidence']}")
        
        if self.failures:
            report_lines.append("\n## Critical Failures\n")
            for i, failure in enumerate(self.failures, 1):
                report_lines.append(f"{i}. {failure}")
        
        if self.warnings:
            report_lines.append("\n## Warnings\n")
            for i, warning in enumerate(self.warnings, 1):
                report_lines.append(f"{i}. {warning}")
        
        if passed:
            report_lines.append("\n## Recommendation\n")
            report_lines.append("[PASS] All critical checks passed. Repo is **COLAB-READY**.")
            report_lines.append("\nSuggested tag: `v0.2`")
        else:
            report_lines.append("\n## Action Items\n")
            report_lines.append("Address the critical failures listed above before deploying to Colab.")
        
        # Write report
        reports_dir = self.root / "reports"
        reports_dir.mkdir(exist_ok=True)
        
        report_path = reports_dir / "colab_ready.md"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        self.log(f"\nReport written to: {report_path}", "INFO")
        
        # Console verdict
        self.log("\n" + "=" * 80, "INFO")
        if passed:
            self.log(f"COLAB-READY: {Colors.GREEN}PASS{Colors.RESET}", "INFO")
            self.log(f"Suggested tag: v0.2", "INFO")
        else:
            self.log(f"COLAB-READY: {Colors.RED}FAIL{Colors.RESET}", "INFO")
            self.log(f"{len(self.failures)} critical failure(s) - see report for details", "INFO")
        self.log("=" * 80, "INFO")
        
        return passed


def main():
    """Main entry point"""
    checker = QAChecker()
    
    try:
        passed = checker.run_all_checks()
        sys.exit(0 if passed else 1)
    except KeyboardInterrupt:
        print("\n\nQA check interrupted by user")
        sys.exit(2)
    except Exception as e:
        print(f"\n\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(3)


if __name__ == "__main__":
    main()

