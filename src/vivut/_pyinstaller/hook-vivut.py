"""The model, the voices and the dictionary."""
from PyInstaller.utils.hooks import collect_all, collect_data_files  # pyright: ignore[reportMissingImports, reportMissingModuleSource]

datas, binaries, hiddenimports = collect_all("sea_g2p")
datas += collect_data_files("vivut")
