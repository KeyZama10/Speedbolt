"""
scripts/setup_check.py
Portable Local Demonstration Setup Verification Script for AdaptWeld.
Checks:
- Python version (>= 3.10)
- Required Python package imports
- Dataset availability (Dataset/gmaw_synthetic_dataset_18k.csv)
- Model artifact availability (ModelTraining/adaptweld_xgb.json)
- Feature schema contract (11 features, quality_score excluded)
- Runtime directory write permissions (data/, reports/)
- AdaptWeld application module imports
"""

import sys
import os
import importlib
from pathlib import Path

# Add project root dynamically to Python sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_python_version() -> bool:
    v = sys.version_info
    print(f"🐍 Python Version: {v.major}.{v.minor}.{v.micro} ... ", end="")
    if v.major >= 3 and v.minor >= 10:
        print("✅ PASS")
        return True
    else:
        print(f"❌ FAIL (Python >= 3.10 required, got {v.major}.{v.minor})")
        return False


def check_packages() -> bool:
    print("\n📦 Checking Required Package Dependencies:")
    required_packages = [
        ("streamlit", "streamlit"),
        ("xgboost", "xgboost"),
        ("scikit-learn", "sklearn"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("plotly", "plotly"),
        ("shap", "shap")
    ]
    all_ok = True
    for display_name, import_name in required_packages:
        try:
            mod = importlib.import_module(import_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"   • {display_name:<16} ({ver}) ... ✅ PASS")
        except ImportError:
            print(f"   • {display_name:<16} ... ❌ FAIL (Not installed)")
            all_ok = False
    return all_ok


def check_artifacts() -> bool:
    print("\n📁 Checking Dataset & Model Artifacts:")
    all_ok = True

    # Dataset check
    dataset_path = PROJECT_ROOT / "Dataset" / "gmaw_synthetic_dataset_18k.csv"
    print(f"   • Training Dataset ({dataset_path.name}) ... ", end="")
    if dataset_path.exists():
        size_mb = dataset_path.stat().st_size / (1024 * 1024)
        print(f"✅ PASS ({size_mb:.2f} MB)")
    else:
        print(f"❌ FAIL (Missing at {dataset_path})")
        all_ok = False

    # Model check
    model_path = PROJECT_ROOT / "ModelTraining" / "adaptweld_xgb.json"
    print(f"   • XGBoost Model ({model_path.name}) ... ", end="")
    if model_path.exists():
        size_kb = model_path.stat().st_size / 1024
        print(f"✅ PASS ({size_kb:.1f} KB)")
    else:
        print(f"⚠️ WARNING (Missing primary model at {model_path}; fallback model will be used)")

    return all_ok


def check_feature_schema() -> bool:
    print("\n📋 Checking Model Feature Schema Contract:")
    try:
        from core.config import FEATURE_ORDER
        print(f"   • Feature count: {len(FEATURE_ORDER)} features ... ", end="")
        if len(FEATURE_ORDER) == 11:
            print("✅ PASS")
        else:
            print(f"❌ FAIL (Expected 11, got {len(FEATURE_ORDER)})")
            return False

        print("   • Data leakage guard (quality_score excluded) ... ", end="")
        if "quality_score" not in FEATURE_ORDER:
            print("✅ PASS")
            return True
        else:
            print("❌ FAIL (quality_score found in FEATURE_ORDER!)")
            return False
    except Exception as e:
        print(f"❌ FAIL ({e})")
        return False


def check_write_permissions() -> bool:
    print("\n💾 Checking Directory Write Permissions:")
    all_ok = True
    dirs_to_check = [
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "reports"
    ]
    for d in dirs_to_check:
        d.mkdir(parents=True, exist_ok=True)
        test_file = d / ".write_test.tmp"
        try:
            test_file.write_text("ok")
            test_file.unlink()
            print(f"   • {d.relative_to(PROJECT_ROOT)}/ directory ... ✅ PASS")
        except Exception as e:
            print(f"   • {d.relative_to(PROJECT_ROOT)}/ directory ... ❌ FAIL ({e})")
            all_ok = False
    return all_ok


def check_app_imports() -> bool:
    print("\n🧩 Checking AdaptWeld Core & Utility Module Imports:")
    modules = [
        "core.config",
        "core.model_service",
        "core.features",
        "utils.explainability",
        "utils.disturbance",
        "utils.optimizer",
        "utils.adaptation_engine",
        "utils.learning_system",
        "utils.ROI_estimator",
        "utils.rag_engine"
    ]
    all_ok = True
    for mod_name in modules:
        try:
            importlib.import_module(mod_name)
            print(f"   • {mod_name:<30} ... ✅ PASS")
        except Exception as e:
            print(f"   • {mod_name:<30} ... ❌ FAIL ({e})")
            all_ok = False
    return all_ok


def main():
    print("=" * 65)
    print("⚡ ADAPTWELD LOCAL DEMONSTRATION SETUP CHECK")
    print("=" * 65)

    p_ok = check_python_version()
    pkg_ok = check_packages()
    art_ok = check_artifacts()
    sch_ok = check_feature_schema()
    w_ok = check_write_permissions()
    imp_ok = check_app_imports()

    print("\n" + "=" * 65)
    if p_ok and pkg_ok and art_ok and sch_ok and w_ok and imp_ok:
        print("🎉 ALL SETUP CHECKS PASSED! AdaptWeld is ready to run.")
        print("   Launch app: streamlit run app.py")
        print("=" * 65)
        sys.exit(0)
    else:
        print("⚠️ SOME SETUP CHECKS FAILED. Please resolve issues above before running.")
        print("=" * 65)
        sys.exit(1)


if __name__ == "__main__":
    main()
