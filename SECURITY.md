# Security

Please report a weakness privately: on the page of this repository, "Security", then "Report a vulnerability", or by mail to security@vivut.org. Do not open a
public issue for it. You get an answer within a week.

Fixes are made for the latest version. What we care about most:

- the server (`vivut serve`): it listens on this machine only, unless you tell it otherwise. If you open it to a network, set `VIVUT_API_KEY` and put a
  proxy with HTTPS in front of it.
- texts that make the normalizer or the engine hang or use very much memory,
- everything that would make the packages load code or data from somewhere else. They never do: model and tables are inside.
