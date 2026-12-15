{ pkgs, ... }:
{
  projectRootFile = "flake.nix";

  programs = {
    nixfmt = {
      enable = true;
      package = pkgs.nixfmt;
    };
    ruff-format = {
      enable = true;
      package = pkgs.ruff;
      lineLength = 100;
    };
    prettier = {
      enable = true;
      package = pkgs.prettier;
      includes = [
        "*.css"
        "*.html"
        "*.js"
        "*.json"
        "*.md"
        "*.yaml"
        "*.yml"
      ];
    };
    taplo = {
      enable = true;
      package = pkgs.taplo;
    };
  };

  settings.global.excludes = [
    ".agents/**"
    ".direnv/**"
    "data/**"
    ".envrc"
    ".gitignore"
    "LICENSE"
    "flake.lock"
    "skills-lock.json"
  ];
}
