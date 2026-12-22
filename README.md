# Lost Constantine · Offline portfolio

A Windows automation portfolio covering image preparation, listing presentation,
and asset collection. The three components pass information through files and a
local SQLite identity registry. The demo uses fictional inputs and runs offline.

## Run the demo

From the repository root on Windows with Python 3.10+ and PowerShell 5.1 or 7:

```powershell
python -B smoke_test.py
```

The three smoke tests require no Python packages. They verify category-first
listing resolution and ambiguity rejection, description formatting, and the
Pinterest collector's eight-file plan. The tests create a temporary SQLite
reservation, listing text and placeholder assets. The collector reads the
Windows SQLite library and validates the plan without copying files.

## Repository layout

- [LC System](lc-system) contains the image preparation, mockup, identity and
  delivery sources. Input category and filename stem resolve the listing while
  the processing ID identifies the generated assets. Full image processing
  requires the packages in its requirements file and separately supplied
  models, mockup templates, fonts and configuration.
- [LC Listing](lc-listing) contains listing schemas, description formatting
  and Story Card rendering. The renderer requires Pillow and separately
  supplied fonts and a logo.
- [LC Pinterest](lc-pinterest) contains a PowerShell collector and a read-only
  SQLite adapter. The collector checks ownership, source hashes and asset
  roles before returning a collection plan. The demo resolves the example
  configuration's relative paths inside its temporary fixture directory.

The portfolio includes the offline components and synthetic tests. Production
launchers, live text generation, metadata sync, shop bindings, authentication
and publishing are outside its scope.

## License and attribution

The original portfolio code has no open-source license grant. The NanoDet
adaptation carries its upstream Apache 2.0 terms. See
[third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license text.
