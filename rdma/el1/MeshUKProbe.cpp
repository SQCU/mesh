#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <libkern/OSAtomic.h>
#include <libkern/c++/OSIterator.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <libkern/version.h>
#include <mach/mach_time.h>

#define MESH_UK_LOG(fmt, ...) IOLog("MeshUKProbe: " fmt "\n", ##__VA_ARGS__)
#define MESH_UK_ALLOWED_BUILD "26B131"
#define MESH_UK_MAX_ITER 64u

// Opaque non-virtual direct-symbol declarations (K5: ZERO virtual methods on private Apple classes).
class IOSurfaceSharedEvent {
public:
	static IOSurfaceSharedEvent *retainFromTask(task_t owningTask, uint32_t handle)
	    __asm__("__ZN20IOSurfaceSharedEvent14retainFromTaskEP4taskj");
	void signalCompleted(uint64_t value)
	    __asm__("__ZN20IOSurfaceSharedEvent15signalCompletedEy");
};

enum MeshUKState : uint32_t {
	kMeshUKDormant = 0,
	kMeshUKLive = 1,
	kMeshUKDraining = 2,
};

enum MeshUKSelector : uint32_t {
	kMeshUKSelStatus = 0,
	kMeshUKSelCountControllers = 1,
	kMeshUKSelQuiesce = 2,
	kMeshUKSelCount = 3,
};

class MeshUKProbe : public IOService {
	OSDeclareDefaultStructors(MeshUKProbe)

public:
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
	void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
	IOReturn newUserClient(task_t owningTask, void *securityID, uint32_t type,
	                       OSDictionary *properties, IOUserClient **handler) APPLE_KEXT_OVERRIDE;

	bool checkAllowedOSBuild() const;
	uint32_t meshState() const { return fState; }
	bool isBuildAllowed() const { return fBuildAllowed; }
	uint32_t countThunderboltControllersBounded() const;
	void transitionState(MeshUKState next);

private:
	IOLock *fStateLock {nullptr};
	volatile uint32_t fState {kMeshUKDormant};
	bool fBuildAllowed {false};
};

class MeshUKProbeUserClient : public IOUserClient {
	OSDeclareDefaultStructors(MeshUKProbeUserClient)

public:
	bool initWithTask(task_t owningTask, void *securityToken, uint32_t type,
	                  OSDictionary *properties) APPLE_KEXT_OVERRIDE;
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
	void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
	IOReturn clientClose() APPLE_KEXT_OVERRIDE;
	IOReturn clientDied() APPLE_KEXT_OVERRIDE;
	IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
	                        IOExternalMethodDispatch *dispatch, OSObject *target,
	                        void *reference) APPLE_KEXT_OVERRIDE;

private:
	void quiesceSession();
	static IOReturn sStatus(MeshUKProbeUserClient *target, void *ref,
	                        IOExternalMethodArguments *args);
	static IOReturn sCountControllers(MeshUKProbeUserClient *target, void *ref,
	                                  IOExternalMethodArguments *args);
	static IOReturn sQuiesce(MeshUKProbeUserClient *target, void *ref,
	                         IOExternalMethodArguments *args);

	static const IOExternalMethodDispatch sMethods[kMeshUKSelCount];

	MeshUKProbe *fProvider {nullptr};
	task_t fTask {nullptr};
	IOLock *fSessionLock {nullptr};
	bool fQuiesced {false};
};

OSDefineMetaClassAndStructors(MeshUKProbe, IOService)
OSDefineMetaClassAndStructors(MeshUKProbeUserClient, IOUserClient)

bool MeshUKProbe::checkAllowedOSBuild() const {
	// osversion is the kernel build string (e.g. "26B131") exported by com.apple.kpi.libkern.
	return strncmp(osversion, MESH_UK_ALLOWED_BUILD, sizeof(MESH_UK_ALLOWED_BUILD) - 1) == 0;
}

void MeshUKProbe::transitionState(MeshUKState next) {
	if (!fStateLock) {
		return;
	}
	IOLockLock(fStateLock);
	fState = next;
	IOLockUnlock(fStateLock);
}

bool MeshUKProbe::start(IOService *provider) {
	if (!IOService::start(provider)) {
		return false;
	}
	fStateLock = IOLockAlloc();
	if (!fStateLock) {
		return false;
	}
	fState = kMeshUKDormant;
	fBuildAllowed = checkAllowedOSBuild();
	MESH_UK_LOG("dormant start (osversion=%s allowed=%d)", osversion, fBuildAllowed ? 1 : 0);
	registerService();
	return true;
}

void MeshUKProbe::stop(IOService *provider) {
	transitionState(kMeshUKDraining);
	if (fStateLock) {
		IOLockFree(fStateLock);
		fStateLock = nullptr;
	}
	IOService::stop(provider);
}

uint32_t MeshUKProbe::countThunderboltControllersBounded() const {
	if (!fBuildAllowed) {
		return 0u;
	}
	OSDictionary *matching = IOService::serviceMatching("IOThunderboltController");
	if (!matching) {
		return 0u;
	}
	OSIterator *it = IOService::getMatchingServices(matching);
	OSSafeReleaseNULL(matching);
	if (!it) {
		return 0u;
	}
	uint32_t count = 0u;
	uint32_t iter = 0u;
	while (iter < MESH_UK_MAX_ITER) {
		OSObject *obj = it->getNextObject();
		if (!obj) {
			break;
		}
		count++;
		iter++;
	}
	OSSafeReleaseNULL(it);
	return count;
}

IOReturn MeshUKProbe::newUserClient(task_t owningTask, void *securityID, uint32_t type,
                                    OSDictionary *properties, IOUserClient **handler) {
	if (!handler) {
		return kIOReturnBadArgument;
	}
	if (IOUserClient::clientHasPrivilege(securityID, kIOClientPrivilegeAdministrator) != kIOReturnSuccess) {
		return kIOReturnNotPrivileged;
	}
	if (!fBuildAllowed) {
		return kIOReturnUnsupported;
	}
	MeshUKProbeUserClient *uc = new MeshUKProbeUserClient;
	if (!uc) {
		return kIOReturnNoMemory;
	}
	if (!uc->initWithTask(owningTask, securityID, type, properties)) {
		uc->release();
		return kIOReturnError;
	}
	if (!uc->attach(this)) {
		uc->release();
		return kIOReturnError;
	}
	if (!uc->start(this)) {
		uc->detach(this);
		uc->release();
		return kIOReturnError;
	}
	*handler = uc;
	return kIOReturnSuccess;
}

const IOExternalMethodDispatch MeshUKProbeUserClient::sMethods[kMeshUKSelCount] = {
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sStatus, 0, 0, 2, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sCountControllers, 0, 0, 1, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sQuiesce, 0, 0, 1, 0 },
};

bool MeshUKProbeUserClient::initWithTask(task_t owningTask, void *securityToken, uint32_t type,
                                         OSDictionary *properties) {
	if (!IOUserClient::initWithTask(owningTask, securityToken, type, properties)) {
		return false;
	}
	fTask = owningTask;
	fSessionLock = IOLockAlloc();
	return fSessionLock != nullptr;
}

bool MeshUKProbeUserClient::start(IOService *provider) {
	fProvider = OSDynamicCast(MeshUKProbe, provider);
	if (!fProvider || !IOUserClient::start(provider)) {
		return false;
	}
	fProvider->transitionState(kMeshUKLive);
	return true;
}

void MeshUKProbeUserClient::quiesceSession() {
	if (fSessionLock) {
		IOLockLock(fSessionLock);
		const bool already = fQuiesced;
		fQuiesced = true;
		IOLockUnlock(fSessionLock);
		if (already) {
			return;
		}
	}
	if (fProvider) {
		fProvider->transitionState(kMeshUKDraining);
		// Stage 0 owns no hardware rings or DART descriptors yet; return cleanly to dormant.
		fProvider->transitionState(kMeshUKDormant);
	}
}

void MeshUKProbeUserClient::stop(IOService *provider) {
	quiesceSession();
	if (fSessionLock) {
		IOLockFree(fSessionLock);
		fSessionLock = nullptr;
	}
	fProvider = nullptr;
	IOUserClient::stop(provider);
}

IOReturn MeshUKProbeUserClient::clientClose() {
	quiesceSession();
	terminate(0);
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::clientDied() {
	quiesceSession();
	return IOUserClient::clientDied();
}

IOReturn MeshUKProbeUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                                               IOExternalMethodDispatch *dispatch, OSObject *target,
                                               void *reference) {
	if (selector >= kMeshUKSelCount) {
		return kIOReturnUnsupported;
	}
	return IOUserClient::externalMethod(selector, args,
	                                    const_cast<IOExternalMethodDispatch *>(&sMethods[selector]),
	                                    this, nullptr);
}

IOReturn MeshUKProbeUserClient::sStatus(MeshUKProbeUserClient *target, void *ref,
                                        IOExternalMethodArguments *args) {
	if (!target || !target->fProvider || !args) {
		return kIOReturnBadArgument;
	}
	args->scalarOutput[0] = target->fProvider->meshState();
	args->scalarOutput[1] = target->fProvider->isBuildAllowed() ? 1ULL : 0ULL;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sCountControllers(MeshUKProbeUserClient *target, void *ref,
                                                  IOExternalMethodArguments *args) {
	if (!target || !target->fProvider || !args) {
		return kIOReturnBadArgument;
	}
	args->scalarOutput[0] = target->fProvider->countThunderboltControllersBounded();
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sQuiesce(MeshUKProbeUserClient *target, void *ref,
                                         IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	target->quiesceSession();
	args->scalarOutput[0] = 1ULL;
	return kIOReturnSuccess;
}

extern "C" {
#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default")))
KMOD_EXPLICIT_DECL(io.mesh.MeshUKProbe, "0.1.0", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
}
