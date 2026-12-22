{
  description = "RL gym development environment";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.nixd
          pkgs.python315
          pkgs.uv
          pkgs.swig
        ];

        env = {
          # pygame use xwayland; crashes using native wayland
          SDL_VIDEODRIVER = "x11";
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
            # numpy
            pkgs.stdenv.cc.cc.lib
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
