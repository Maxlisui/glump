# SPDX-License-Identifier: Apache-2.0

{
  description = "Glump — development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};

      commonPackages = with pkgs; [
        # convenience
        gdb
        git
        python3
        just

        # build tools
        cmake
        ninja
        pkg-config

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

        # nixpkgs' AdaptiveCpp is built against LLVM 18, so use the matching
        # stdenv to keep the compiler and C++ standard library consistent.
        acpp = (pkgs.mkShell.override { stdenv = pkgs.llvmPackages_18.stdenv; }) {
          packages = commonPackages ++ [
            pkgs.adaptivecpp
            # AdaptiveCpp's omp flow links against clang's OpenMP runtime.
            pkgs.llvmPackages_18.openmp
          ];

          shellHook = ''
            # Use the CPU/OpenMP backend by default. Override ACPP_TARGETS
            # before entering the shell to select another compilation flow
            # (for example "generic").
            export ACPP_TARGETS="''${ACPP_TARGETS:-omp}"

            echo "Glump dev shell — $(acpp --acpp-version | sed -n '2p' | sed 's/^ *//')"
            echo "Configure:  cmake --preset debug"
            echo "Build:      cmake --build --preset debug"
          '';
        };
      };
    };
}
