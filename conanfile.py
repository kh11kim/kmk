from conan import ConanFile
from conan.tools.files import copy
import os


class KmkConan(ConanFile):
    name = "kmk"
    version = "0.1.2"
    description = "Keypoint-based multi-fingered hand kinematics and configuration tools."
    license = "proprietary"
    url = "https://rmc-github.robotic.dlr.de/kim-kn/kmk.git"
    homepage = "https://rmc-github.robotic.dlr.de/kim-kn/kmk.git"
    author = "kim-kn"
    package_type = "python-require"
    topics = ("kinematics", "hand-modeling", "robotics")
    
    # Export sources
    exports_sources = "src/*", "tests/*", "visualize/*", "scripts/*", "docs/*", "README.md", "pyproject.toml"
    
    # Requirements from pyproject.toml
    requires = [
        "numpy/[>=2.0.0 <3]",
        "pyyaml/[>=6.0.1 <7]",
        "scipy/[>=1.13.0 <2]",
        "tyro/[>=0.8.12 <1]",
        "viser/[>=1.0.24 <2]",
        "yourdfpy/[>=0.0.60 <1]",
    ]
    
    def package(self):
        """Package the Python source code"""
        # Copy source code
        copy(self, "src/*", src=self.source_folder, dst=os.path.join(self.package_folder, "src"))
        copy(self, "pyproject.toml", src=self.source_folder, dst=self.package_folder)
        copy(self, "README.md", src=self.source_folder, dst=self.package_folder)
