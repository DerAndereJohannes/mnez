{
  description = "mnez development shell: Python, uv and the libraries pip wheels and Qt need on NixOS";

  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      forAllSystems = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ];
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          python = pkgs.python314;
          libs = with pkgs; [
            stdenv.cc.cc.lib
            zlib
            libGL
            libxkbcommon
            fontconfig
            freetype
            dbus
            glib
            wayland
            libx11
            libxcb
            libxcb-cursor
            libxcb-image
            libxcb-keysyms
            libxcb-render-util
            libxcb-util
            libxcb-wm
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.uv
            ];
            shellHook = ''
              export UV_PYTHON="${python}/bin/python3"
              export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath libs}:$LD_LIBRARY_PATH"
            '';
          };
        }
      );
    };
}
