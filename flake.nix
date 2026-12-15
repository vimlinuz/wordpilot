{
  description = "wordpilot - Shakespeare-trained word autocomplete";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      treefmt-nix,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        treefmtEval = treefmt-nix.lib.evalModule pkgs ./treefmt.nix;
        pythonEnv = pkgs.python3.withPackages (
          p: with p; [
            torchWithoutCuda
            numpy
            fastapi
            uvicorn
            pytest
          ]
        );
      in
      {
        formatter = treefmtEval.config.build.wrapper;
        checks.formatting = treefmtEval.config.build.check self;
        devShells.default = pkgs.mkShell {
          packages = [
            pythonEnv
            pkgs.nodejs
            pkgs.skills
            treefmtEval.config.build.wrapper
          ];
        };
      }
    );
}
