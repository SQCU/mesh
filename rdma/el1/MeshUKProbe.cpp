#include <IOKit/IODMACommand.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOWorkLoop.h>
#include <libkern/OSAtomic.h>
#include <libkern/c++/OSIterator.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <mach/mach_time.h>

#define MESH_UK_LOG(fmt, ...) IOLog("MeshUKProbe: " fmt "\n", ##__VA_ARGS__)
#define MESH_UK_ALLOWED_BUILD "26B131"
#define MESH_UK_MAX_ITER 64u
#define MESH_UK_MAX_PIN_BYTES (64ULL * 1024ULL * 1024ULL)

// Opaque non-virtual direct-symbol declarations (K5: ZERO virtual methods on private Apple classes;
// K9: NEVER call IOThunderboltController::copyMapper() which returns IOThunderboltMultiMapper!).
// Every symbol below is verified verbatim against KDK 26B131 arm64e exports via bin/mesh-kext-audit.py.
class IOSurfaceSharedEventListener : public OSObject {
public:
	static IOSurfaceSharedEventListener *listenerWithWorkLoop(IOWorkLoop *workLoop)
	    __asm__("__ZN28IOSurfaceSharedEventListener20listenerWithWorkLoopEP10IOWorkLoop");
};

class IOSurfaceSharedEvent : public OSObject {
public:
	typedef void (*NotifyAction)(OSObject *target, IOSurfaceSharedEvent *event,
	                             uint64_t value, uint64_t options);

	static IOSurfaceSharedEvent *retainFromTask(task_t owningTask, uint32_t portName)
	    __asm__("__ZN20IOSurfaceSharedEvent14retainFromTaskEP4taskj");
	IOReturn notifyListener(IOSurfaceSharedEventListener *listener, uint64_t value,
	                        uint64_t options, OSObject *target, NotifyAction action)
	    __asm__("__ZN20IOSurfaceSharedEvent14notifyListenerEP28IOSurfaceSharedEventListeneryyP8OSObjectPFvS3_PS_yyE");
	void signalCompleted(uint64_t value)
	    __asm__("__ZN20IOSurfaceSharedEvent15signalCompletedEy");
};

class IOThunderboltController : public IOService {
public:
	// Opaque non-virtual handle; NEVER declare copyMapper() (K9).
};

class IOThunderboltTransmitQueue : public OSObject {
public:
	static IOThunderboltTransmitQueue *withController(IOThunderboltController *ctrl)
	    __asm__("__ZN26IOThunderboltTransmitQueue14withControllerEP23IOThunderboltController");
	IOReturn setRingSize(uint32_t ringSize)
	    __asm__("__ZN26IOThunderboltTransmitQueue11setRingSizeEj");
	IOReturn enableRawMode(bool enable)
	    __asm__("__ZN26IOThunderboltTransmitQueue13enableRawModeEb");
	IOReturn setPanicOnDoubleBuffer(bool enable)
	    __asm__("__ZN26IOThunderboltTransmitQueue22setPanicOnDoubleBufferEb");
	IOReturn allocate()
	    __asm__("__ZN26IOThunderboltTransmitQueue8allocateEv");
	IOReturn deallocate()
	    __asm__("__ZN26IOThunderboltTransmitQueue10deallocateEv");
	IOReturn start()
	    __asm__("__ZN26IOThunderboltTransmitQueue5startEv");
	IOReturn stop()
	    __asm__("__ZN26IOThunderboltTransmitQueue4stopEv");
	IOReturn shutdown()
	    __asm__("__ZN26IOThunderboltTransmitQueue8shutdownEv");
	void closeGate()
	    __asm__("__ZN26IOThunderboltTransmitQueue9closeGateEv");
	void openGate()
	    __asm__("__ZN26IOThunderboltTransmitQueue8openGateEv");
	void completeAllCommands(IOReturn status)
	    __asm__("__ZN26IOThunderboltTransmitQueue19completeAllCommandsEi");
	IOReturn getHopID(uint16_t *outHopID)
	    __asm__("__ZN26IOThunderboltTransmitQueue8getHopIDEPt");
	IOMapper *copyMapper() const
	    __asm__("__ZNK26IOThunderboltTransmitQueue10copyMapperEv");
	IOMemoryDescriptor *copyDescriptorMemory()
	    __asm__("__ZN26IOThunderboltTransmitQueue20copyDescriptorMemoryEv");
};

class IOThunderboltReceiveQueue : public OSObject {
public:
	static IOThunderboltReceiveQueue *withController(IOThunderboltController *ctrl)
	    __asm__("__ZN25IOThunderboltReceiveQueue14withControllerEP23IOThunderboltController");
	IOReturn setRingSize(uint32_t ringSize)
	    __asm__("__ZN25IOThunderboltReceiveQueue11setRingSizeEj");
	IOReturn enableRawMode(bool enable)
	    __asm__("__ZN25IOThunderboltReceiveQueue13enableRawModeEb");
	IOReturn setPanicOnDoubleBuffer(bool enable)
	    __asm__("__ZN25IOThunderboltReceiveQueue22setPanicOnDoubleBufferEb");
	IOReturn allocate()
	    __asm__("__ZN25IOThunderboltReceiveQueue8allocateEv");
	IOReturn deallocate()
	    __asm__("__ZN25IOThunderboltReceiveQueue10deallocateEv");
	IOReturn start()
	    __asm__("__ZN25IOThunderboltReceiveQueue5startEv");
	IOReturn stop()
	    __asm__("__ZN25IOThunderboltReceiveQueue4stopEv");
	IOReturn shutdown()
	    __asm__("__ZN25IOThunderboltReceiveQueue8shutdownEv");
	void closeGate()
	    __asm__("__ZN25IOThunderboltReceiveQueue9closeGateEv");
	void openGate()
	    __asm__("__ZN25IOThunderboltReceiveQueue8openGateEv");
	void completeAllCommands(IOReturn status)
	    __asm__("__ZN25IOThunderboltReceiveQueue19completeAllCommandsEi");
	IOReturn getHopID(uint16_t *outHopID)
	    __asm__("__ZN25IOThunderboltReceiveQueue8getHopIDEPt");
	IOMapper *copyMapper() const
	    __asm__("__ZNK25IOThunderboltReceiveQueue10copyMapperEv");
	IOMemoryDescriptor *copyDescriptorMemory()
	    __asm__("__ZN25IOThunderboltReceiveQueue20copyDescriptorMemoryEv");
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
	kMeshUKSelPinBuffer = 3,
	kMeshUKSelUnpinBuffer = 4,
	kMeshUKSelAttachEvents = 5,
	kMeshUKSelArmLoopback = 6,
	kMeshUKSelRingAlloc = 7,
	kMeshUKSelRingFree = 8,
	kMeshUKSelCount = 9,
};

class MeshUKProbe : public IOService {
	OSDeclareDefaultStructors(MeshUKProbe)

public:
	bool start(IOService *provider) APPLE_KEXT_OVERRIDE;
	void stop(IOService *provider) APPLE_KEXT_OVERRIDE;
	void free() APPLE_KEXT_OVERRIDE;
	IOReturn newUserClient(task_t owningTask, void *securityID, uint32_t type,
	                       OSDictionary *properties, IOUserClient **handler) APPLE_KEXT_OVERRIDE;

	bool checkAllowedOSBuild() const;
	uint32_t meshState() const { return fState; }
	bool isBuildAllowed() const { return fBuildAllowed; }
	uint32_t countThunderboltControllersBounded() const;
	IOThunderboltController *copyThunderboltControllerBounded(uint32_t targetIdx) const;
	IOMapper *copyRingDartMapperBounded(uint32_t targetIdx) const;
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
	void free() APPLE_KEXT_OVERRIDE;
	IOReturn clientClose() APPLE_KEXT_OVERRIDE;
	IOReturn clientDied() APPLE_KEXT_OVERRIDE;
	IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
	                        IOExternalMethodDispatch *dispatch, OSObject *target,
	                        void *reference) APPLE_KEXT_OVERRIDE;

private:
	void releaseRingsLockedSafe();
	void unpinBufferLockedSafe();
	void detachEventsLockedSafe();
	void quiesceSession();

	static void sOnTxEventSignaled(OSObject *target, IOSurfaceSharedEvent *event,
	                               uint64_t value, uint64_t replyValue);

	static IOReturn sStatus(MeshUKProbeUserClient *target, void *ref,
	                        IOExternalMethodArguments *args);
	static IOReturn sCountControllers(MeshUKProbeUserClient *target, void *ref,
	                                  IOExternalMethodArguments *args);
	static IOReturn sQuiesce(MeshUKProbeUserClient *target, void *ref,
	                         IOExternalMethodArguments *args);
	static IOReturn sPinBuffer(MeshUKProbeUserClient *target, void *ref,
	                           IOExternalMethodArguments *args);
	static IOReturn sUnpinBuffer(MeshUKProbeUserClient *target, void *ref,
	                             IOExternalMethodArguments *args);
	static IOReturn sAttachEvents(MeshUKProbeUserClient *target, void *ref,
	                              IOExternalMethodArguments *args);
	static IOReturn sArmLoopback(MeshUKProbeUserClient *target, void *ref,
	                             IOExternalMethodArguments *args);
	static IOReturn sRingAlloc(MeshUKProbeUserClient *target, void *ref,
	                           IOExternalMethodArguments *args);
	static IOReturn sRingFree(MeshUKProbeUserClient *target, void *ref,
	                          IOExternalMethodArguments *args);

	static const IOExternalMethodDispatch sMethods[kMeshUKSelCount];

	MeshUKProbe *fProvider {nullptr};
	task_t fTask {nullptr};
	IOLock *fSessionLock {nullptr};
	bool fQuiesced {false};

	// Stage 2 raw-mode NHI TX/RX ring state (strictly torn down BEFORE DART unmap in quiesceSession / clientDied).
	IOThunderboltController *fRingCtrl {nullptr};
	IOThunderboltTransmitQueue *fTxQueue {nullptr};
	IOThunderboltReceiveQueue *fRxQueue {nullptr};
	uint16_t fTxHopID {0};
	uint16_t fRxHopID {0};
	uint32_t fRingSize {0};

	// Stage 1 DART-pinned buffer state (strictly released in quiesceSession / clientDied).
	IOMemoryDescriptor *fPinnedMD {nullptr};
	IODMACommand *fPinnedDMA {nullptr};
	IOMapper *fPinnedMapper {nullptr};
	uint64_t fPinnedBytes {0};

	// Stage 1 private IOWorkLoop + MTLSharedEvent (IOSurfaceSharedEvent) loopback state.
	IOWorkLoop *fWorkLoop {nullptr};
	IOSurfaceSharedEventListener *fEvListener {nullptr};
	IOSurfaceSharedEvent *fTxEvent {nullptr};
	IOSurfaceSharedEvent *fRxEvent {nullptr};
	volatile uint64_t fCallbacksFired {0};
	volatile uint64_t fLastCallbackMachTime {0};
};

OSDefineMetaClassAndStructors(MeshUKProbe, IOService)
OSDefineMetaClassAndStructors(MeshUKProbeUserClient, IOUserClient)

bool MeshUKProbe::checkAllowedOSBuild() const {
	IORegistryEntry *root = IORegistryEntry::getRegistryRoot();
	if (!root) {
		return false;
	}
	OSObject *prop = root->copyProperty("OS Build Version");
	OSString *str = OSDynamicCast(OSString, prop);
	const bool ok = (str != nullptr) && str->isEqualTo(MESH_UK_ALLOWED_BUILD);
	OSSafeReleaseNULL(prop);
	return ok;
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
	MESH_UK_LOG("dormant start (expected=%s allowed=%d)", MESH_UK_ALLOWED_BUILD, fBuildAllowed ? 1 : 0);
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

IOThunderboltController *MeshUKProbe::copyThunderboltControllerBounded(uint32_t targetIdx) const {
	if (!fBuildAllowed) {
		return nullptr;
	}
	OSDictionary *matching = IOService::serviceMatching("IOThunderboltController");
	if (!matching) {
		return nullptr;
	}
	OSIterator *it = IOService::getMatchingServices(matching);
	OSSafeReleaseNULL(matching);
	if (!it) {
		return nullptr;
	}
	IOThunderboltController *found = nullptr;
	uint32_t idx = 0u;
	uint32_t iter = 0u;
	while (iter < MESH_UK_MAX_ITER) {
		OSObject *obj = it->getNextObject();
		if (!obj) {
			break;
		}
		if (idx == targetIdx) {
			IOService *svc = OSDynamicCast(IOService, obj);
			if (svc) {
				svc->retain();
				found = reinterpret_cast<IOThunderboltController *>(svc);
			}
			break;
		}
		idx++;
		iter++;
	}
	OSSafeReleaseNULL(it);
	return found;
}

IOMapper *MeshUKProbe::copyRingDartMapperBounded(uint32_t targetIdx) const {
	if (!fBuildAllowed || targetIdx >= 4u) {
		return nullptr;
	}
	// Resolve dedicated single-ring AppleGen3DART mapper (tx-2 is unused by NHI control/TB-IP/RDMA).
	// Avoids IOThunderboltMultiMapper (K9), which overwrites outAddr across per-ring DARTs.
	static const char *const kRingNubs[4] = {
		"mapper-acio0-tx-2",
		"mapper-acio1-tx-2",
		"mapper-acio2-tx-2",
		"mapper-acio3-tx-2",
	};
	uint32_t matched = 0u;
	for (uint32_t i = 0u; i < 4u; i++) {
		OSDictionary *match = IOService::nameMatching(kRingNubs[i]);
		if (!match) {
			continue;
		}
		IOService *nub = IOService::copyMatchingService(match);
		OSSafeReleaseNULL(match);
		if (!nub) {
			continue;
		}
		if (matched == targetIdx) {
			IOMapper *found = nullptr;
			OSIterator *cit = nub->getChildIterator(gIOServicePlane);
			if (cit) {
				uint32_t citer = 0u;
				while (citer < 8u) {
					OSObject *obj = cit->getNextObject();
					if (!obj) {
						break;
					}
					IOMapper *m = OSDynamicCast(IOMapper, obj);
					if (m) {
						m->retain();
						found = m;
						break;
					}
					citer++;
				}
				OSSafeReleaseNULL(cit);
			}
			nub->release();
			return found;
		}
		nub->release();
		matched++;
	}
	return nullptr;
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
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sStatus, 0, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sCountControllers, 0, 0, 1, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sQuiesce, 0, 0, 1, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sPinBuffer, 3, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sUnpinBuffer, 0, 0, 1, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sAttachEvents, 2, 0, 2, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sArmLoopback, 2, 0, 2, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sRingAlloc, 2, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sRingFree, 0, 0, 1, 0 },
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

void MeshUKProbeUserClient::releaseRingsLockedSafe() {
	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltReceiveQueue *rxq = nullptr;
	IOThunderboltController *ctrl = nullptr;

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		txq = fTxQueue;
		rxq = fRxQueue;
		ctrl = fRingCtrl;
		fTxQueue = nullptr;
		fRxQueue = nullptr;
		fRingCtrl = nullptr;
		fTxHopID = 0;
		fRxHopID = 0;
		fRingSize = 0;
		IOLockUnlock(fSessionLock);
	}
	// Strict K4 NHI teardown order: stop -> closeGate+completeAllCommands+openGate -> shutdown -> deallocate -> release.
	if (txq) {
		txq->stop();
		txq->closeGate();
		txq->completeAllCommands(kIOReturnAborted);
		txq->openGate();
		txq->shutdown();
		txq->deallocate();
		txq->release();
	}
	if (rxq) {
		rxq->stop();
		rxq->closeGate();
		rxq->completeAllCommands(kIOReturnAborted);
		rxq->openGate();
		rxq->shutdown();
		rxq->deallocate();
		rxq->release();
	}
	if (ctrl) {
		ctrl->release();
	}
}

void MeshUKProbeUserClient::unpinBufferLockedSafe() {
	IODMACommand *dma = nullptr;
	IOMemoryDescriptor *md = nullptr;
	IOMapper *mapper = nullptr;

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		dma = fPinnedDMA;
		md = fPinnedMD;
		mapper = fPinnedMapper;
		fPinnedDMA = nullptr;
		fPinnedMD = nullptr;
		fPinnedMapper = nullptr;
		fPinnedBytes = 0;
		IOLockUnlock(fSessionLock);
	}
	// Strict DART teardown order (K4): clearMemoryDescriptor -> complete -> release.
	if (dma) {
		dma->clearMemoryDescriptor();
		dma->release();
	}
	if (md) {
		md->complete(kIODirectionInOut);
		md->release();
	}
	if (mapper) {
		mapper->release();
	}
}

void MeshUKProbeUserClient::detachEventsLockedSafe() {
	IOSurfaceSharedEvent *tx = nullptr;
	IOSurfaceSharedEvent *rx = nullptr;
	IOSurfaceSharedEventListener *listener = nullptr;
	IOWorkLoop *wl = nullptr;

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		tx = fTxEvent;
		rx = fRxEvent;
		listener = fEvListener;
		wl = fWorkLoop;
		fTxEvent = nullptr;
		fRxEvent = nullptr;
		fEvListener = nullptr;
		fWorkLoop = nullptr;
		IOLockUnlock(fSessionLock);
	}
	OSSafeReleaseNULL(tx);
	OSSafeReleaseNULL(rx);
	OSSafeReleaseNULL(listener);
	OSSafeReleaseNULL(wl);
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
	}
	// K4: quiesce & deallocate NHI rings BEFORE unmapping DART buffers or releasing events.
	releaseRingsLockedSafe();
	detachEventsLockedSafe();
	unpinBufferLockedSafe();
	if (fProvider) {
		fProvider->transitionState(kMeshUKDormant);
	}
}

void MeshUKProbeUserClient::stop(IOService *provider) {
	quiesceSession();
	fProvider = nullptr;
	IOUserClient::stop(provider);
}

void MeshUKProbeUserClient::free() {
	quiesceSession();
	if (fSessionLock) {
		IOLockFree(fSessionLock);
		fSessionLock = nullptr;
	}
	IOUserClient::free();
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

void MeshUKProbeUserClient::sOnTxEventSignaled(OSObject *target, IOSurfaceSharedEvent *event,
                                               uint64_t value, uint64_t replyValue) {
	MeshUKProbeUserClient *self = OSDynamicCast(MeshUKProbeUserClient, target);
	if (!self || !self->fSessionLock) {
		return;
	}
	IOSurfaceSharedEvent *rx = nullptr;
	IOLockLock(self->fSessionLock);
	if (!self->fQuiesced && self->fRxEvent) {
		rx = self->fRxEvent;
		rx->retain();
	}
	IOLockUnlock(self->fSessionLock);
	if (!rx) {
		return;
	}
	self->fLastCallbackMachTime = mach_absolute_time();
	OSIncrementAtomic64(reinterpret_cast<volatile SInt64 *>(&self->fCallbacksFired));
	// Direct non-virtual EL1 GPU wakeup — ZERO userspace involvement!
	rx->signalCompleted(replyValue);
	rx->release();
}

IOReturn MeshUKProbeUserClient::sStatus(MeshUKProbeUserClient *target, void *ref,
                                        IOExternalMethodArguments *args) {
	if (!target || !target->fProvider || !args) {
		return kIOReturnBadArgument;
	}
	args->scalarOutput[0] = target->fProvider->meshState();
	args->scalarOutput[1] = target->fProvider->isBuildAllowed() ? 1ULL : 0ULL;
	args->scalarOutput[2] = target->fCallbacksFired;
	args->scalarOutput[3] = target->fPinnedBytes;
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

IOReturn MeshUKProbeUserClient::sPinBuffer(MeshUKProbeUserClient *target, void *ref,
                                           IOExternalMethodArguments *args) {
	if (!target || !target->fProvider || !target->fTask || !args) {
		return kIOReturnBadArgument;
	}
	const uint64_t va = args->scalarInput[0];
	const uint64_t len = args->scalarInput[1];
	const uint32_t ctrlIdx = static_cast<uint32_t>(args->scalarInput[2]);
	if (va == 0 || len == 0 || len > MESH_UK_MAX_PIN_BYTES || (va & 0x3FFFULL) != 0 || (len & 0x3FFFULL) != 0) {
		return kIOReturnBadArgument;
	}
	target->unpinBufferLockedSafe();

	IOMapper *mapper = target->fProvider->copyRingDartMapperBounded(ctrlIdx);
	if (!mapper) {
		return kIOReturnNoDevice;
	}

	IOMemoryDescriptor *md = IOMemoryDescriptor::withAddressRange(
	    static_cast<mach_vm_address_t>(va), static_cast<mach_vm_size_t>(len),
	    kIODirectionInOut, target->fTask);
	if (!md) {
		mapper->release();
		return kIOReturnNoMemory;
	}
	IOReturn kr = md->prepare(kIODirectionInOut);
	if (kr != kIOReturnSuccess) {
		md->release();
		mapper->release();
		return kr;
	}

	const uint64_t pgSz = mapper->getPageSize();
	const UInt32 dmaAlign = (pgSz >= 4096ULL && pgSz <= 65536ULL) ? static_cast<UInt32>(pgSz) : 16384u;
	IODMACommand *dma = IODMACommand::withSpecification(
	    IODMACommand::OutputHost64, 64, 0, IODMACommand::kMapped, 0, dmaAlign, mapper, nullptr);
	if (!dma) {
		md->complete(kIODirectionInOut);
		md->release();
		mapper->release();
		return kIOReturnNoMemory;
	}
	kr = dma->setMemoryDescriptor(md, true);
	if (kr != kIOReturnSuccess) {
		dma->release();
		md->complete(kIODirectionInOut);
		md->release();
		mapper->release();
		return kr;
	}

	UInt64 offset = 0;
	uint64_t firstIOVA = 0;
	uint64_t firstLen = 0;
	uint64_t totalMapped = 0;
	uint32_t nSegs = 0;
	uint32_t iter = 0;
	while (offset < len && iter < MESH_UK_MAX_ITER) {
		IODMACommand::Segment64 seg = {0, 0};
		UInt32 numSeg = 1;
		kr = dma->gen64IOVMSegments(&offset, &seg, &numSeg);
		if (kr != kIOReturnSuccess || numSeg == 0) {
			break;
		}
		if (nSegs == 0) {
			firstIOVA = seg.fIOVMAddr;
			firstLen = seg.fLength;
		}
		totalMapped += seg.fLength;
		nSegs++;
		iter++;
	}

	bool quiesced = false;
	IOLockLock(target->fSessionLock);
	quiesced = target->fQuiesced;
	if (!quiesced) {
		target->fPinnedMD = md;
		target->fPinnedDMA = dma;
		target->fPinnedMapper = mapper;
		target->fPinnedBytes = totalMapped;
	}
	IOLockUnlock(target->fSessionLock);

	if (quiesced) {
		dma->clearMemoryDescriptor();
		dma->release();
		md->complete(kIODirectionInOut);
		md->release();
		mapper->release();
		return kIOReturnAborted;
	}

	args->scalarOutput[0] = nSegs;
	args->scalarOutput[1] = firstIOVA;
	args->scalarOutput[2] = firstLen;
	args->scalarOutput[3] = totalMapped;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sUnpinBuffer(MeshUKProbeUserClient *target, void *ref,
                                             IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	target->unpinBufferLockedSafe();
	args->scalarOutput[0] = 1ULL;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sAttachEvents(MeshUKProbeUserClient *target, void *ref,
                                              IOExternalMethodArguments *args) {
	if (!target || !target->fTask || !args) {
		return kIOReturnBadArgument;
	}
	const uint32_t txPort = static_cast<uint32_t>(args->scalarInput[0]);
	const uint32_t rxPort = static_cast<uint32_t>(args->scalarInput[1]);
	if (txPort == 0 || rxPort == 0) {
		return kIOReturnBadArgument;
	}
	target->detachEventsLockedSafe();

	IOWorkLoop *wl = IOWorkLoop::workLoop();
	if (!wl) {
		return kIOReturnNoMemory;
	}
	IOSurfaceSharedEventListener *listener = IOSurfaceSharedEventListener::listenerWithWorkLoop(wl);
	if (!listener) {
		wl->release();
		return kIOReturnNoMemory;
	}
	IOSurfaceSharedEvent *tx = IOSurfaceSharedEvent::retainFromTask(target->fTask, txPort);
	IOSurfaceSharedEvent *rx = IOSurfaceSharedEvent::retainFromTask(target->fTask, rxPort);
	if (!tx || !rx) {
		OSSafeReleaseNULL(tx);
		OSSafeReleaseNULL(rx);
		listener->release();
		wl->release();
		return kIOReturnNotFound;
	}

	bool quiesced = false;
	IOLockLock(target->fSessionLock);
	quiesced = target->fQuiesced;
	if (!quiesced) {
		target->fWorkLoop = wl;
		target->fEvListener = listener;
		target->fTxEvent = tx;
		target->fRxEvent = rx;
	}
	IOLockUnlock(target->fSessionLock);

	if (quiesced) {
		tx->release();
		rx->release();
		listener->release();
		wl->release();
		return kIOReturnAborted;
	}

	args->scalarOutput[0] = 1ULL;
	args->scalarOutput[1] = 1ULL;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sArmLoopback(MeshUKProbeUserClient *target, void *ref,
                                             IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const uint64_t targetVal = args->scalarInput[0];
	const uint64_t replyVal = args->scalarInput[1];

	IOSurfaceSharedEvent *tx = nullptr;
	IOSurfaceSharedEventListener *listener = nullptr;
	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fTxEvent && target->fEvListener) {
		tx = target->fTxEvent;
		listener = target->fEvListener;
		tx->retain();
		listener->retain();
	}
	IOLockUnlock(target->fSessionLock);

	if (!tx || !listener) {
		OSSafeReleaseNULL(tx);
		OSSafeReleaseNULL(listener);
		return kIOReturnNotReady;
	}
	IOReturn kr = tx->notifyListener(listener, targetVal, replyVal, target,
	                                 &MeshUKProbeUserClient::sOnTxEventSignaled);
	tx->release();
	listener->release();

	args->scalarOutput[0] = (kr == kIOReturnSuccess) ? 1ULL : 0ULL;
	args->scalarOutput[1] = target->fCallbacksFired;
	return kr;
}

IOReturn MeshUKProbeUserClient::sRingAlloc(MeshUKProbeUserClient *target, void *ref,
                                           IOExternalMethodArguments *args) {
	if (!target || !target->fProvider || !args) {
		return kIOReturnBadArgument;
	}
	const uint32_t ctrlIdx = static_cast<uint32_t>(args->scalarInput[0]);
	const uint32_t ringSize = static_cast<uint32_t>(args->scalarInput[1]);
	if (ctrlIdx >= 4u || ringSize < 8u || ringSize > 256u || (ringSize & (ringSize - 1u)) != 0u) {
		return kIOReturnBadArgument;
	}
	target->releaseRingsLockedSafe();

	IOThunderboltController *ctrl = target->fProvider->copyThunderboltControllerBounded(ctrlIdx);
	if (!ctrl) {
		return kIOReturnNoDevice;
	}
	IOThunderboltTransmitQueue *txq = IOThunderboltTransmitQueue::withController(ctrl);
	IOThunderboltReceiveQueue *rxq = IOThunderboltReceiveQueue::withController(ctrl);
	if (!txq || !rxq) {
		OSSafeReleaseNULL(txq);
		OSSafeReleaseNULL(rxq);
		ctrl->release();
		return kIOReturnNoMemory;
	}

	// K4: mandatory setPanicOnDoubleBuffer(false) before allocate/start.
	txq->setPanicOnDoubleBuffer(false);
	rxq->setPanicOnDoubleBuffer(false);
	txq->setRingSize(ringSize);
	rxq->setRingSize(ringSize);
	txq->enableRawMode(true);
	rxq->enableRawMode(true);

	IOReturn kr = txq->allocate();
	if (kr != kIOReturnSuccess) {
		txq->release();
		rxq->release();
		ctrl->release();
		return kr;
	}
	kr = rxq->allocate();
	if (kr != kIOReturnSuccess) {
		txq->shutdown();
		txq->deallocate();
		txq->release();
		rxq->release();
		ctrl->release();
		return kr;
	}

	uint16_t txHop = 0, rxHop = 0;
	txq->getHopID(&txHop);
	rxq->getHopID(&rxHop);

	uint64_t txDescBytes = 0, rxDescBytes = 0;
	IOMemoryDescriptor *txDesc = txq->copyDescriptorMemory();
	if (txDesc) {
		txDescBytes = txDesc->getLength();
		txDesc->release();
	}
	IOMemoryDescriptor *rxDesc = rxq->copyDescriptorMemory();
	if (rxDesc) {
		rxDescBytes = rxDesc->getLength();
		rxDesc->release();
	}

	// Verify per-ring mapper isolation (not IOThunderboltMultiMapper).
	uint64_t mapperFlags = 0;
	IOMapper *txMap = txq->copyMapper();
	if (txMap) {
		const char *cn = txMap->getMetaClass() ? txMap->getMetaClass()->getClassName() : "";
		if (cn && strcmp(cn, "IOThunderboltMultiMapper") != 0) {
			mapperFlags |= 1ULL;
		}
		txMap->release();
	}
	IOMapper *rxMap = rxq->copyMapper();
	if (rxMap) {
		const char *cn = rxMap->getMetaClass() ? rxMap->getMetaClass()->getClassName() : "";
		if (cn && strcmp(cn, "IOThunderboltMultiMapper") != 0) {
			mapperFlags |= 2ULL;
		}
		rxMap->release();
	}

	bool quiesced = false;
	IOLockLock(target->fSessionLock);
	quiesced = target->fQuiesced;
	if (!quiesced) {
		target->fRingCtrl = ctrl;
		target->fTxQueue = txq;
		target->fRxQueue = rxq;
		target->fTxHopID = txHop;
		target->fRxHopID = rxHop;
		target->fRingSize = ringSize;
	}
	IOLockUnlock(target->fSessionLock);

	if (quiesced) {
		txq->stop();
		txq->closeGate();
		txq->completeAllCommands(kIOReturnAborted);
		txq->openGate();
		txq->shutdown();
		txq->deallocate();
		txq->release();
		rxq->stop();
		rxq->closeGate();
		rxq->completeAllCommands(kIOReturnAborted);
		rxq->openGate();
		rxq->shutdown();
		rxq->deallocate();
		rxq->release();
		ctrl->release();
		return kIOReturnAborted;
	}

	args->scalarOutput[0] = (static_cast<uint64_t>(txHop) << 16) | static_cast<uint64_t>(rxHop);
	args->scalarOutput[1] = txDescBytes;
	args->scalarOutput[2] = rxDescBytes;
	args->scalarOutput[3] = mapperFlags;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sRingFree(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	target->releaseRingsLockedSafe();
	args->scalarOutput[0] = 1ULL;
	return kIOReturnSuccess;
}

extern "C" {
#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default")))
KMOD_EXPLICIT_DECL(io.mesh.MeshUKProbe, "0.3.0", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
}
