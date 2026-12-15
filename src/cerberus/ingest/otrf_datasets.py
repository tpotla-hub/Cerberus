"""The 20 OTRF Security-Datasets atomic Windows datasets used in the MVP (approved 2026-12-15).

Grouped by the tactic each one stands for in this project. Techniques are not listed here:
they are read from each dataset's metadata YAML.
"""

DATASETS: dict[str, str] = {
    # credential access
    "SDWIN-190518202151": "credential_access",  # Empire Mimikatz LogonPasswords
    "SDWIN-201018195009": "credential_access",  # LSASS memory dump via comsvcs.dll
    "SDWIN-190301174830": "credential_access",  # Empire DCSync
    "SDWIN-201019002900": "credential_access",  # SAM copy via esentutl VSS
    "SDWIN-230718151900": "credential_access",  # NTDS.dit via ntdsutil
    # lateral movement
    "SDWIN-190518210125": "lateral_movement",  # Empire Invoke SMBExec
    "SDWIN-190518211456": "lateral_movement",  # Empire Invoke PSRemoting
    "SDWIN-190518211052": "lateral_movement",  # Empire DCOM ShellWindows
    "SDWIN-200921001437": "lateral_movement",  # Empire Invoke WMI
    "SDWIN-201219070027": "lateral_movement",  # Remote scheduled task creation
    # execution
    "SDWIN-190518182022": "execution",  # Empire VBS execution
    "SDWIN-201102041306": "execution",  # PowerShell HTTP listener
    "SDWIN-201029001615": "execution",  # Python HTTP server
    "SDWIN-201022025808": "execution",  # Mshta VBScript executes PowerShell
    # persistence
    "SDWIN-190319023812": "persistence",  # Empire userland registry Run keys
    "SDWIN-200921175806": "persistence",  # Empire elevated scheduled tasks
    "SDWIN-190518184306": "persistence",  # Empire elevated WMI eventing
    # discovery
    "SDWIN-190319020147": "discovery",  # net localgroup administrators
    "SDWIN-190518201207": "discovery",  # net group "Domain Admins"
    "SDWIN-190519005224": "discovery",  # remote NetSessionEnum
}

REPO_RAW = "https://raw.githubusercontent.com/OTRF/Security-Datasets/master/"
METADATA_URL = REPO_RAW + "datasets/atomic/_metadata/{dataset_id}.yaml"
