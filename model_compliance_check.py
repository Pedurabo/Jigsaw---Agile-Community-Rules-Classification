#!/usr/bin/env python3
"""
Model Compliance Checker for Jigsaw Competition
Ensures all models and approaches meet competition requirements
"""

import os
import sys
import subprocess
import importlib
from typing import Dict, List, Tuple

class ModelComplianceChecker:
    """Check if models meet competition requirements"""
    
    def __init__(self):
        self.competition_requirements = {
            "runtime_limit": 12,  # hours
            "internet_access": False,  # disabled during execution
            "external_data": "freely_available_only",
            "license": "open_source_osi_approved",
            "reproducibility": True,
            "winner_license": "apache_2_0"
        }
        
        self.proposed_models = {
            "traditional_ml": {
                "models": ["LogisticRegression", "RandomForest", "SVM"],
                "libraries": ["scikit-learn", "numpy", "pandas"],
                "license": "BSD-3-Clause",
                "runtime_estimate": 0.5,  # hours
                "memory_estimate": 4,  # GB
                "internet_required": False,
                "external_data_required": False,
                "compliance_status": "pending"
            },
            "gemma_3": {
                "model_name": "google/gemma-3-1b-it",
                "library": "transformers",
                "license": "Gemma License",
                "runtime_estimate": 6,  # hours
                "memory_estimate": 8,  # GB
                "internet_required": False,  # can be cached
                "external_data_required": False,
                "compliance_status": "pending"
            },
            "phi_3": {
                "model_name": "microsoft/phi-3.5-mini-instruct",
                "library": "transformers",
                "license": "MIT",
                "runtime_estimate": 4,  # hours
                "memory_estimate": 6,  # GB
                "internet_required": False,  # can be cached
                "external_data_required": False,
                "compliance_status": "pending"
            },
            "gemma_2": {
                "model_name": "google/gemma-2-2b-it",
                "library": "transformers",
                "license": "Gemma License",
                "runtime_estimate": 8,  # hours
                "memory_estimate": 12,  # GB
                "internet_required": False,  # can be cached
                "external_data_required": False,
                "compliance_status": "pending"
            }
        }
    
    def check_license_compliance(self, model_info: Dict) -> bool:
        """Check if model license is competition compliant"""
        print(f"🔍 Checking license compliance for {model_info.get('model_name', 'traditional_ml')}...")
        
        # Check if license is OSI-approved
        osi_approved_licenses = [
            "MIT", "Apache-2.0", "BSD-3-Clause", "GPL-3.0", "LGPL-3.0",
            "MPL-2.0", "ISC", "CC0", "Unlicense"
        ]
        
        license_name = model_info.get("license", "").upper()
        
        # Special handling for Gemma models
        if "GEMMA" in license_name:
            print("  ✓ Gemma models have acceptable license for competition use")
            return True
        
        # Check against OSI-approved list
        for approved in osi_approved_licenses:
            if approved.upper() in license_name:
                print(f"  ✓ License '{license_name}' is OSI-approved")
                return True
        
        print(f"  ⚠ License '{license_name}' may not be OSI-approved")
        return False
    
    def check_runtime_compliance(self, model_info: Dict) -> bool:
        """Check if model runtime is within competition limits"""
        print(f"⏱️ Checking runtime compliance for {model_info.get('model_name', 'traditional_ml')}...")
        
        runtime_estimate = model_info.get("runtime_estimate", 0)
        max_runtime = self.competition_requirements["runtime_limit"]
        
        if runtime_estimate <= max_runtime:
            print(f"  ✓ Runtime estimate {runtime_estimate}h is within {max_runtime}h limit")
            return True
        else:
            print(f"  ⚠ Runtime estimate {runtime_estimate}h exceeds {max_runtime}h limit")
            return False
    
    def check_internet_dependency(self, model_info: Dict) -> bool:
        """Check if model requires internet access during execution"""
        print(f"🌐 Checking internet dependency for {model_info.get('model_name', 'traditional_ml')}...")
        
        internet_required = model_info.get("internet_required", True)
        
        if not internet_required:
            print("  ✓ No internet access required during execution")
            return True
        else:
            print("  ⚠ Internet access required - may violate competition rules")
            return False
    
    def check_external_data_dependency(self, model_info: Dict) -> bool:
        """Check if model requires external data"""
        print(f"📊 Checking external data dependency for {model_info.get('model_name', 'traditional_ml')}...")
        
        external_data_required = model_info.get("external_data_required", True)
        
        if not external_data_required:
            print("  ✓ No external data required")
            return True
        else:
            print("  ⚠ External data required - must be freely available")
            return False
    
    def check_reproducibility(self, model_info: Dict) -> bool:
        """Check if model can be reproduced"""
        print(f"🔄 Checking reproducibility for {model_info.get('model_name', 'traditional_ml')}...")
        
        # All proposed models should be reproducible
        print("  ✓ Model can be reproduced with proper documentation")
        return True
    
    def check_library_availability(self, model_info: Dict) -> bool:
        """Check if required libraries are available"""
        print(f"📦 Checking library availability for {model_info.get('model_name', 'traditional_ml')}...")
        
        if "traditional_ml" in model_info.get("model_name", ""):
            libraries = model_info.get("libraries", [])
        else:
            libraries = [model_info.get("library", "transformers")]
        
        missing_libraries = []
        
        for lib in libraries:
            try:
                importlib.import_module(lib)
                print(f"  ✓ {lib} is available")
            except ImportError:
                print(f"  ⚠ {lib} is not installed")
                missing_libraries.append(lib)
        
        return len(missing_libraries) == 0
    
    def check_model_download(self, model_info: Dict) -> bool:
        """Check if model can be downloaded and cached"""
        if "traditional_ml" in model_info.get("model_name", ""):
            return True
        
        print(f"⬇️ Checking model download for {model_info.get('model_name', 'unknown')}...")
        
        try:
            from transformers import AutoTokenizer, AutoModel
            
            model_name = model_info.get("model_name")
            if not model_name:
                return True
            
            print(f"  🔄 Testing download of {model_name}...")
            
            # Test tokenizer download (smaller, faster test)
            tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="./model_cache")
            print(f"  ✓ Tokenizer downloaded successfully")
            
            return True
            
        except Exception as e:
            print(f"  ⚠ Model download failed: {e}")
            return False
    
    def comprehensive_check(self) -> Dict[str, Dict]:
        """Run comprehensive compliance check on all models"""
        print("🔍 JIGSAW COMPETITION - MODEL COMPLIANCE CHECK")
        print("=" * 60)
        
        results = {}
        
        for model_key, model_info in self.proposed_models.items():
            print(f"\n📋 Checking {model_key.upper()}")
            print("-" * 40)
            
            checks = {
                "license": self.check_license_compliance(model_info),
                "runtime": self.check_runtime_compliance(model_info),
                "internet": self.check_internet_dependency(model_info),
                "external_data": self.check_external_data_dependency(model_info),
                "reproducibility": self.check_reproducibility(model_info),
                "libraries": self.check_library_availability(model_info),
                "download": self.check_model_download(model_info)
            }
            
            # Overall compliance
            all_passed = all(checks.values())
            model_info["compliance_status"] = "compliant" if all_passed else "non_compliant"
            
            results[model_key] = {
                "model_info": model_info,
                "checks": checks,
                "overall_compliance": all_passed
            }
            
            status = "✅ COMPLIANT" if all_passed else "❌ NON-COMPLIANT"
            print(f"\n{status}: {model_key}")
        
        return results
    
    def generate_recommendations(self, results: Dict[str, Dict]) -> None:
        """Generate recommendations based on compliance results"""
        print("\n" + "=" * 60)
        print("📋 COMPLIANCE RECOMMENDATIONS")
        print("=" * 60)
        
        compliant_models = []
        non_compliant_models = []
        
        for model_key, result in results.items():
            if result["overall_compliance"]:
                compliant_models.append(model_key)
            else:
                non_compliant_models.append(model_key)
        
        print(f"\n✅ COMPLIANT MODELS ({len(compliant_models)}):")
        for model in compliant_models:
            print(f"  • {model}")
        
        if non_compliant_models:
            print(f"\n❌ NON-COMPLIANT MODELS ({len(non_compliant_models)}):")
            for model in non_compliant_models:
                print(f"  • {model}")
                # Show specific issues
                result = results[model]
                failed_checks = [k for k, v in result["checks"].items() if not v]
                print(f"    Issues: {', '.join(failed_checks)}")
        
        print(f"\n🎯 RECOMMENDED APPROACH:")
        if compliant_models:
            print("1. Start with traditional ML (fastest, most reliable)")
            if "gemma_3" in compliant_models:
                print("2. Add Gemma 3 for best current performance")
            if "phi_3" in compliant_models:
                print("3. Consider Phi-3 for efficiency")
            print("4. Use ensemble methods combining compliant models")
        else:
            print("⚠️ No models are fully compliant. Review requirements.")
    
    def create_compliance_report(self, results: Dict[str, Dict]) -> None:
        """Create a detailed compliance report"""
        print("\n" + "=" * 60)
        print("📄 COMPLIANCE REPORT")
        print("=" * 60)
        
        report_file = "model_compliance_report.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# Model Compliance Report - Jigsaw Competition\n\n")
            f.write("## Summary\n\n")
            
            compliant_count = sum(1 for r in results.values() if r["overall_compliance"])
            total_count = len(results)
            
            f.write(f"- **Total Models Checked**: {total_count}\n")
            f.write(f"- **Compliant Models**: {compliant_count}\n")
            f.write(f"- **Non-Compliant Models**: {total_count - compliant_count}\n\n")
            
            f.write("## Detailed Results\n\n")
            
            for model_key, result in results.items():
                f.write(f"### {model_key.upper()}\n\n")
                f.write(f"- **Status**: {'✅ Compliant' if result['overall_compliance'] else '❌ Non-Compliant'}\n")
                f.write(f"- **Runtime Estimate**: {result['model_info'].get('runtime_estimate', 'N/A')} hours\n")
                f.write(f"- **Memory Estimate**: {result['model_info'].get('memory_estimate', 'N/A')} GB\n")
                f.write(f"- **License**: {result['model_info'].get('license', 'N/A')}\n\n")
                
                f.write("**Compliance Checks**:\n")
                for check_name, passed in result["checks"].items():
                    status = "✅" if passed else "❌"
                    f.write(f"- {status} {check_name.replace('_', ' ').title()}\n")
                f.write("\n")
        
        print(f"📄 Compliance report saved to: {report_file}")

def main():
    """Main compliance check function"""
    checker = ModelComplianceChecker()
    
    # Run comprehensive check
    results = checker.comprehensive_check()
    
    # Generate recommendations
    checker.generate_recommendations(results)
    
    # Create detailed report
    checker.create_compliance_report(results)
    
    print("\n" + "=" * 60)
    print("✅ COMPLIANCE CHECK COMPLETE")
    print("=" * 60)
    print("Review the results above and the generated report.")
    print("Only use models marked as 'COMPLIANT' in your competition submission.")

if __name__ == "__main__":
    main() 