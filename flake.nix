# SPDX-License-Identifier: Apache-2.0

{
  description = "Glump — development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};

      pythonWithPackages = pkgs.python3.withPackages (ps: with ps; [
        sphinx
        myst-parser
        breathe
        furo
        plotly
      ]);

      commonPackages = with pkgs; [
        # convenience
        gdb
        git
        pythonWithPackages
        just

        # build tools
        cmake
        ninja
        pkg-config
        ccache

        # documentation
        doxygen

        # test files
        git-lfs

        # MPI
        openmpi

        # clang-format/-tidy
        llvmPackages.clang-tools 
      ];
    in
    {
      devShells.${system} = {
        default = (pkgs.mkShell.override { stdenv = pkgs.gcc13Stdenv; }) {
          packages = commonPackages;

          shellHook = ''
            echo "Glump dev shell — GCC $(gcc -dumpversion)"
            echo "Configure:  cmake --preset debug"
            echo "Build:      cmake --build --preset debug"
          '';
        };

        clang = (pkgs.mkShell.override { stdenv = pkgs.llvmPackages.stdenv; }) {
          packages = commonPackages;

          shellHook = ''
            echo "Glump dev shell — $(clang --version | head -n1)"
            echo "Configure:  cmake --preset debug"
            echo "Build:      cmake --build --preset debug"
          '';
        };

        # nixpkgs' AdaptiveCpp is built against LLVM 20, so use the matching
        # stdenv to keep the compiler and C++ standard library consistent.
        acpp = (pkgs.mkShell.override { stdenv = pkgs.llvmPackages_20.stdenv; }) {
          packages = commonPackages ++ [
            pkgs.adaptivecpp
            # AdaptiveCpp's omp flow links against clang's OpenMP runtime.
            pkgs.llvmPackages_20.openmp
          ];

          shellHook = ''
            # Use the OpenMP library-only flavor by default. AdaptiveCpp 25.10
            # can crash in its accelerated-CPU SubCfgFormationPass on reduction
            # kernels. Override ACPP_TARGETS before entering the shell to select
            # another flavor or compilation flow (for example "omp" or "generic").
            export ACPP_TARGETS="''${ACPP_TARGETS:-omp.library-only}"

            echo "Glump dev shell — $(acpp --acpp-version | sed -n '2p' | sed 's/^ *//')"
            echo "Configure:  cmake --preset debug"
            echo "Build:      cmake --build --preset debug"
          '';
        };
      };
    };
}
