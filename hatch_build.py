import platform
import sys
from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        # 1. Block builds/installs from source (sdist) on non-Windows x64 systems
        if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
            raise RuntimeError(
                "This package only supports 64-bit Windows (win_amd64)."
            )

        if self.target_name == "wheel":
            build_data["tag"] = "cp315-none-win_amd64"
