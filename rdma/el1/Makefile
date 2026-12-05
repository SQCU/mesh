NAME   := MeshUKProbe
BUNDLE := build/$(NAME).kext
BIN    := $(BUNDLE)/Contents/MacOS/$(NAME)
CTL    := build/mesh-uk-ctl

XCODE_DEV ?= /Applications/Xcode-26.4.1.app/Contents/Developer
SDK       := $(XCODE_DEV)/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
CLANGXX   := $(XCODE_DEV)/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++

CXXFLAGS := -arch arm64e -isysroot $(SDK) \
	-nostdinc -I$(SDK)/System/Library/Frameworks/Kernel.framework/Headers \
	-mkernel -fapple-kext -fno-builtin -fno-common -fno-exceptions -fno-rtti \
	-DKERNEL -DKERNEL_PRIVATE -DDRIVER_PRIVATE -DAPPLE -DNeXT \
	-std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-parameter
LDFLAGS  := -nostdlib -Xlinker -kext -lkmodc++ -lkmod -lcc_kext

.PHONY: all kext ctl audit clean
all: $(BIN) $(CTL) audit

kext: $(BIN)
ctl: $(CTL)

$(BIN): $(NAME).cpp Info.plist
	mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<
	cp Info.plist $(BUNDLE)/Contents/Info.plist
	codesign -f -s - $(BUNDLE)

$(CTL): mesh-uk-ctl.mm
	mkdir -p $(@D)
	clang++ -O2 -std=c++17 -fobjc-arc -Wall -Wextra -Werror -Wno-unused-parameter \
		-framework Foundation -framework IOKit -framework Metal -framework IOSurface \
		-o $@ $<

audit: $(BIN)
	python3 ../../bin/mesh-kext-audit.py --sources $(NAME).cpp --plist Info.plist --binary $(BIN)

clean:
	rm -rf build
