# ruff: noqa: E501

from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape


def multibranch_config(repo_url: str, script_path: str) -> str:
    return f"""<?xml version="1.1" encoding="UTF-8"?>
<org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject plugin="workflow-multibranch">
  <actions/>
  <description>Multibranch pipeline for torch_pytorch_project. Discovers Git branches and runs Jenkinsfile.</description>
  <displayName>torch-pytorch-project</displayName>
  <properties/>
  <folderViews class="jenkins.branch.MultiBranchProjectViewHolder" plugin="branch-api">
    <owner class="org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject" reference="../.."/>
  </folderViews>
  <healthMetrics>
    <com.cloudbees.hudson.plugins.folder.health.WorstChildHealthMetric plugin="cloudbees-folder">
      <nonRecursive>false</nonRecursive>
    </com.cloudbees.hudson.plugins.folder.health.WorstChildHealthMetric>
  </healthMetrics>
  <icon class="jenkins.branch.MetadataActionFolderIcon" plugin="branch-api">
    <owner class="org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject" reference="../.."/>
  </icon>
  <orphanedItemStrategy class="com.cloudbees.hudson.plugins.folder.computed.DefaultOrphanedItemStrategy" plugin="cloudbees-folder">
    <pruneDeadBranches>true</pruneDeadBranches>
    <daysToKeep>30</daysToKeep>
    <numToKeep>20</numToKeep>
    <abortBuilds>false</abortBuilds>
  </orphanedItemStrategy>
  <triggers>
    <com.cloudbees.hudson.plugins.folder.computed.PeriodicFolderTrigger plugin="cloudbees-folder">
      <spec>H/5 * * * *</spec>
      <interval>300000</interval>
    </com.cloudbees.hudson.plugins.folder.computed.PeriodicFolderTrigger>
  </triggers>
  <disabled>false</disabled>
  <sources class="jenkins.branch.MultiBranchProject$BranchSourceList" plugin="branch-api">
    <data>
      <jenkins.branch.BranchSource>
        <source class="jenkins.plugins.git.GitSCMSource" plugin="git">
          <id>torch-pytorch-project-git</id>
          <remote>{escape(repo_url)}</remote>
          <credentialsId/>
          <traits>
            <jenkins.plugins.git.traits.BranchDiscoveryTrait/>
            <jenkins.plugins.git.traits.TagDiscoveryTrait/>
          </traits>
        </source>
        <strategy class="jenkins.branch.DefaultBranchPropertyStrategy">
          <properties class="empty-list"/>
        </strategy>
      </jenkins.branch.BranchSource>
    </data>
    <owner class="org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject" reference="../.."/>
  </sources>
  <factory class="org.jenkinsci.plugins.workflow.multibranch.WorkflowBranchProjectFactory">
    <owner class="org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject" reference="../.."/>
    <scriptPath>{escape(script_path)}</scriptPath>
  </factory>
</org.jenkinsci.plugins.workflow.multibranch.WorkflowMultiBranchProject>
"""


def install(jenkins_home: Path, job_name: str, repo_url: str, script_path: str, force: bool) -> Path:
    job_dir = jenkins_home.expanduser() / "jobs" / job_name
    config_path = job_dir / "config.xml"
    if config_path.exists() and not force:
        raise FileExistsError(f"{config_path} already exists. Re-run with --force to overwrite.")
    job_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(multibranch_config(repo_url, script_path), encoding="utf-8")
    return config_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install local Jenkins multibranch job.")
    parser.add_argument("--jenkins-home", default="~/.jenkins")
    parser.add_argument("--job-name", default="torch-pytorch-project")
    parser.add_argument("--repo-url", default="https://github.com/tapanbhoi/torch_pytorch_project.git")
    parser.add_argument("--script-path", default="Jenkinsfile")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run:
        print(multibranch_config(args.repo_url, args.script_path))
        return 0
    path = install(
        jenkins_home=Path(args.jenkins_home),
        job_name=args.job_name,
        repo_url=args.repo_url,
        script_path=args.script_path,
        force=args.force,
    )
    print(f"Installed Jenkins multibranch config: {path}")
    print("Reload Jenkins configuration from disk, then scan the multibranch job.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
