{
  description = "RL development environment";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfreePredicate =
          pkg:
          builtins.elem (nixpkgs.lib.getName pkg) [
            "cuda_crt"
            "cuda_cudart"
            "cuda_nvcc"
            "cccl"
            "libnvvm"
            "nvidia-x11"
          ];
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.nixd
          pkgs.python315
          pkgs.uv
          pkgs.swig
          pkgs.cudaPackages.cuda_nvcc
          pkgs.cudaPackages.cuda_cudart
        ];

        env = {
          # cuda
          CUDA_HOME = "${pkgs.cudaPackages.cuda_nvcc}";
          CUDACXX = "${pkgs.cudaPackages.cuda_nvcc}/bin/nvcc";
          CPATH = "${pkgs.cudaPackages.cuda_cudart}/include''${"CPATH:+:$CPATH"}";
          TRITON_DEFAULT_FP_FUSION = 1;

          # pygame use xwayland; crashes using native wayland
          SDL_VIDEODRIVER = "x11";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            # numpy
            pkgs.stdenv.cc.cc.lib

            # cuda
            pkgs.linuxPackages.nvidia_x11

            # pygame
            pkgs.libGL
            pkgs.libx11
            pkgs.libxext
            pkgs.libxrandr
            pkgs.libxcursor
            pkgs.libxi
            pkgs.libxfixes
            pkgs.libxscrnsaver
            pkgs.libxkbcommon
            pkgs.wayland
            pkgs.libdecor

            # pillow
            pkgs.libtiff
            (pkgs.libjpeg.override { enableJpeg8 = true; })
            pkgs.openjpeg
            pkgs.libimagequant
            pkgs.libxcb
          ];
        };

        shellHook = ''
          					uv sync --frozen
        '';
      };
    };
}
