# Security policy

## Reporting a vulnerability

Ask for a private contact channel in a minimal [repository issue](https://github.com/LimeGS/winding-field/issues/new)
and share the details privately with the maintainers. When GitHub offers
**Report a vulnerability** on the repository's [security page](https://github.com/LimeGS/winding-field/security),
you can use that private form directly.

Please do not open a public issue containing an exploit, a credential, or
real scroll data.

## Scope and expectations

This is research code with no network service, no authentication and no
user accounts. The realistic security surface is:

- **Data handling**: the code can read caller-declared local inputs and remote
  Zarr arrays at runtime.
  The contribution policy excludes new scan data, labels, coordinates, AFV
  files and weights; a redistribution exception requires explicit review of
  the applicable terms (see [`DATA.md`](DATA.md)).
- **Credentials**: no credentials belong in this repository. If you spot a
  committed secret, report it privately so it can be rotated and removed.

There is no bug bounty and no response-time guarantee; reports are handled on
a best-effort basis.
