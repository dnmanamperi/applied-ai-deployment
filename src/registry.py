"""Model registry and lifecycle management module.

Tracks versioned model packages, evaluation metrics, approval states, and deployment pointers.
Lifecycle states:
- PENDING_MANUAL_APPROVAL (Initial state upon passing evaluation gate)
- APPROVED (Authorized by lead engineer / CI/CD for production deployment)
- REJECTED (Failed quality gate or rejected by reviewer)
- DEPRECATED (Superseded by a newer release)
"""

import argparse
import datetime
import json
import os
import shutil
import sys
from pathlib import Path

REGISTRY_METADATA_FILE = "artifacts/registry/registry_manifest.json"

class ModelRegistry:
    def __init__(self, registry_file: str = REGISTRY_METADATA_FILE):
        self.registry_file = registry_file
        os.makedirs(os.path.dirname(self.registry_file), exist_ok=True)
        self.manifest = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.registry_file):
            try:
                with open(self.registry_file, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "model_package_group": "grid-transformer-fault-detector",
            "active_production_version": None,
            "packages": {}
        }

    def _save(self):
        with open(self.registry_file, "w") as f:
            json.dump(self.manifest, f, indent=2)

    def register_package(self, version: str, model_artifact_path: str, eval_report_path: str) -> dict:
        if not os.path.exists(eval_report_path):
            raise FileNotFoundError(f"Evaluation report not found: {eval_report_path}")

        with open(eval_report_path, "r") as f:
            eval_report = json.load(f)

        if not eval_report.get("gate_passed", False):
            print(f"[REGISTRY REJECTED] Version {version} failed evaluation gate. Registration blocked.")
            record = {
                "version": version,
                "status": "REJECTED",
                "registered_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "artifact_path": model_artifact_path,
                "metrics": eval_report.get("metrics"),
                "rejection_reasons": eval_report.get("rejection_reasons"),
            }
            self.manifest["packages"][version] = record
            self._save()
            return record

        record = {
            "version": version,
            "status": "PENDING_MANUAL_APPROVAL",
            "registered_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "artifact_path": model_artifact_path,
            "metrics": eval_report.get("metrics"),
            "approval": {
                "approved_by": None,
                "approved_at": None,
                "comments": None
            }
        }
        self.manifest["packages"][version] = record
        self._save()
        print(f"[REGISTRY] Registered version {version} with status PENDING_MANUAL_APPROVAL")
        return record

    def approve_package(self, version: str, approver: str = "Lead-Electrical-AI-Engineer", comments: str = "Approved for high-voltage grid deployment") -> dict:
        if version not in self.manifest["packages"]:
            raise ValueError(f"Version {version} not found in model registry")

        pkg = self.manifest["packages"][version]
        if pkg["status"] == "REJECTED":
            raise ValueError(f"Cannot approve rejected version {version}")

        pkg["status"] = "APPROVED"
        pkg["approval"] = {
            "approved_by": approver,
            "approved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "comments": comments
        }
        self._save()
        print(f"[REGISTRY] Successfully APPROVED version {version} by {approver}")
        return pkg

    def promote_to_production(self, version: str) -> dict:
        if version not in self.manifest["packages"]:
            raise ValueError(f"Version {version} not found in registry")

        pkg = self.manifest["packages"][version]
        if pkg["status"] != "APPROVED":
            raise ValueError(f"Cannot promote version {version}: status is '{pkg['status']}', must be 'APPROVED'")

        previous = self.manifest["active_production_version"]
        self.manifest["active_production_version"] = version
        pkg["deployed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._save()
        print(f"[REGISTRY] Promoted version {version} to ACTIVE PRODUCTION (Previous: {previous})")
        return pkg

    def rollback(self, target_version: str) -> dict:
        if target_version not in self.manifest["packages"]:
            raise ValueError(f"Target rollback version {target_version} does not exist")

        target_pkg = self.manifest["packages"][target_version]
        if target_pkg["status"] != "APPROVED":
            raise ValueError(f"Cannot rollback to unapproved version {target_version}")

        previous = self.manifest["active_production_version"]
        self.manifest["active_production_version"] = target_version
        self.manifest["last_rollback"] = {
            "from_version": previous,
            "to_version": target_version,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
        }
        self._save()
        print(f"[REGISTRY ROLLBACK] Successfully rolled back active production: {previous} -> {target_version}")
        return target_pkg

def main():
    parser = argparse.ArgumentParser(description="Model Registry and Approval CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # register
    reg_parser = subparsers.add_parser("register")
    reg_parser.add_argument("--version", type=str, required=True)
    reg_parser.add_argument("--artifact", type=str, required=True)
    reg_parser.add_argument("--eval-report", type=str, default="artifacts/evaluation_report.json")

    # approve
    app_parser = subparsers.add_parser("approve")
    app_parser.add_argument("--version", type=str, required=True)
    app_parser.add_argument("--approver", type=str, default="Lead-Grid-Operations-Engineer")

    # promote
    prom_parser = subparsers.add_parser("promote")
    prom_parser.add_argument("--version", type=str, required=True)

    # rollback
    rb_parser = subparsers.add_parser("rollback")
    rb_parser.add_argument("--target-version", type=str, required=True)

    # status
    subparsers.add_parser("status")

    args = parser.parse_args()
    reg = ModelRegistry()

    if args.command == "register":
        reg.register_package(args.version, args.artifact, args.eval_report)
    elif args.command == "approve":
        reg.approve_package(args.version, args.approver)
    elif args.command == "promote":
        reg.promote_to_production(args.version)
    elif args.command == "rollback":
        reg.rollback(args.target_version)
    elif args.command == "status":
        print(json.dumps(reg.manifest, indent=2))

if __name__ == "__main__":
    main()
