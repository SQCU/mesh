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

LIB    := build/libmesh-direct-nhi.a

.PHONY: all kext kext-darwin25 ctl lib audit clean
all: $(BIN) $(LIB) $(CTL) audit

kext: $(BIN)
kext-darwin25: $(NAME).cpp Info.plist
	mkdir -p build-darwin25/$(NAME).kext/Contents/MacOS
	$(CLANGXX) $(CXXFLAGS) -DMESH_UK_DARWIN25=1 $(LDFLAGS) -o build-darwin25/$(NAME).kext/Contents/MacOS/$(NAME) $(NAME).cpp
	cp Info.plist build-darwin25/$(NAME).kext/Contents/Info.plist
	codesign -f -s - build-darwin25/$(NAME).kext
	python3 ../../bin/mesh-kext-audit.py --sources $(NAME).cpp --plist Info.plist --binary build-darwin25/$(NAME).kext/Contents/MacOS/$(NAME)
lib: $(LIB)
ctl: $(CTL)

$(BIN): $(NAME).cpp Info.plist
	mkdir -p $(@D)
	$(CLANGXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<
	cp Info.plist $(BUNDLE)/Contents/Info.plist
	codesign -f -s - $(BUNDLE)

build/mesh-direct-nhi.o: mesh-direct-nhi.c mesh-direct-nhi.h
	mkdir -p $(@D)
	clang -O3 -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter -c -o $@ $<

$(LIB): build/mesh-direct-nhi.o
	ar rcs $@ $<

$(CTL): mesh-uk-ctl.mm $(LIB) mesh-direct-nhi.h
	mkdir -p $(@D)
	clang++ -O3 -std=c++17 -fobjc-arc -Wall -Wextra -Werror -Wno-unused-parameter \
		-framework Foundation -framework IOKit -framework Metal -framework IOSurface \
		-o $@ mesh-uk-ctl.mm $(LIB)

audit: $(BIN)
	python3 ../../bin/mesh-kext-audit.py --sources $(NAME).cpp --plist Info.plist --binary $(BIN)

clean:
	rm -rf build
