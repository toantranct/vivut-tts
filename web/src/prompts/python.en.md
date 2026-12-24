Install ViVút in this project and try it. ViVút is a Python library that turns Vietnamese text into speech. It runs entirely on this machine and needs no API key and no GPU.

1. Read the documentation first: https://vivut.org/llms.txt and https://vivut.org/en/docs/start.md
   If they cannot be opened, do step 2 first and read the help inside the package: `python -c "import vivut; help(vivut.ViVut)"`
2. Check whether the project uses pip, uv or poetry and install the package `vivut` with that tool (Python 3.10 or later). If there is no project yet, create a virtual environment in this folder.
3. Create a new file `vivut_example.py` that reads the sentence "Xin chào! Hôm nay là ngày 24/12." and saves it as `hello.wav`. Do not write numbers and dates out in words, the library does that.
4. Run the file. If something fails, fix it and run it again.
5. Tell me the path of the audio file and what you changed. Ask me before you edit existing files.
