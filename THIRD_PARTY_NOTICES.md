# Third-Party Notices

This project incorporates or references the following open-source software:

## Zero-to-Heroes / UnitySpy (`unity-spy-.net4.5`)
- Repository: https://github.com/Zero-to-Heroes/unity-spy-.net4.5
- Original Author: HackF5 / Zero-to-Heroes (Firestone)
- License: MIT License
- Modifications:
  - Restricted Windows process handle acquisition strictly to read-only access
    (`PROCESS_VM_READ | PROCESS_QUERY_INFORMATION`, `0x0410`) via `OpenProcess`
    and explicit `CloseHandle` disposal.
  - Packaged as a minimal x64 console probe (`ArenaDraftProbe`) streaming arena
    draft state snapshots as JSON Lines over `stdout`.
