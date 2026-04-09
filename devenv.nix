{ pkgs, lib, config, inputs, ... }:

{
  packages = with pkgs; [
    ollama
    llvmPackages.openmp
    typst-live
    tinymist
    typstyle
  ];

  processes = {
    ollama = {
      exec = "${pkgs.ollama}/bin/ollama serve";
    };
    caffeine = {
      exec = "caffeinate -d";
    };
  };

  languages = {
    python = {
      enable = true;
      uv.enable = true;
      venv = {
        enable = true;
        requirements = ''
          numpy
          scipy
          matplotlib
        '';
      };
    };

    typst = {
      enable = true;
    };
  };
}
