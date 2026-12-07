.PHONY: drivers test run clean

drivers:
	$(MAKE) -C deps/xbx-driver-macos build/libxreal_xbx.dylib
	$(MAKE) -C deps/trackir5-driver-macos build/libtrackir5.dylib

test:
	python3 -m unittest discover -s tests -p "test_*.py" -v

run: drivers
	python3 tools/visualizer_server.py

clean:
	$(MAKE) -C deps/xbx-driver-macos clean
	$(MAKE) -C deps/trackir5-driver-macos clean
