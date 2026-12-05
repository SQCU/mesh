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
#define MESH_UK_MAX_PIN_BYTES (256ULL * 1024ULL * 1024ULL)
#define MESH_UK_MAX_ARENA_EXTENTS 128u
#define MESH_UK_MAX_EXTENT_BYTES (1ULL << 30)
#define MESH_UK_VER_PACKED ((0ULL << 32) | (7ULL << 16) | 1ULL)
#define MESH_UK_FEATURES 0x1FULL
#define MESH_UK_WIRE_POOL 16u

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

struct IOThunderboltHopIDRange {
	uint16_t min;
	uint16_t max;
};

struct MeshTBCompletion {
	void *target;
	void (*action)(void *target, void *param, IOReturn status, void *obj);
	void *param;
};

class IOThunderboltPort : public IOService {
public:
	uint32_t getPortNumber()
	    __asm__("__ZN17IOThunderboltPort13getPortNumberEv");
};

class IOThunderboltSwitch : public IOService {
public:
	IOThunderboltPort *portAtIndex(int idx, bool createIfMissing)
	    __asm__("__ZN19IOThunderboltSwitch11portAtIndexEib");
};

class IOThunderboltController : public IOService {
public:
	// Opaque non-virtual handle; NEVER declare copyMapper() (K9).
	IOThunderboltPort *getNHIPort()
	    __asm__("__ZN23IOThunderboltController10getNHIPortEv");
	IOThunderboltSwitch *getRootSwitch()
	    __asm__("__ZN23IOThunderboltController13getRootSwitchEv");
};

class IOThunderboltTransmitCommand;
class IOThunderboltReceiveCommand;

class IOThunderboltTransmitQueue : public OSObject {
public:
	static IOThunderboltTransmitQueue *withController(IOThunderboltController *ctrl)
	    __asm__("__ZN26IOThunderboltTransmitQueue14withControllerEP23IOThunderboltController");
	IOReturn setRingSize(uint32_t ringSize)
	    __asm__("__ZN26IOThunderboltTransmitQueue11setRingSizeEj");
	IOReturn enableRawMode(bool enable)
	    __asm__("__ZN26IOThunderboltTransmitQueue13enableRawModeEb");
	IOReturn enableE2EFlowControl(bool enable)
	    __asm__("__ZN26IOThunderboltTransmitQueue20enableE2EFlowControlEb");
	IOReturn setFlags(uint32_t flags)
	    __asm__("__ZN26IOThunderboltTransmitQueue8setFlagsEj");
	IOReturn setQueueType(uint16_t qtype)
	    __asm__("__ZN26IOThunderboltTransmitQueue12setQueueTypeEt");
	IOReturn setInterruptStride(uint32_t stride)
	    __asm__("__ZN26IOThunderboltTransmitQueue18setInterruptStrideEj");
	IOReturn setMaxFrameSize(uint64_t maxBytes)
	    __asm__("__ZN26IOThunderboltTransmitQueue15setMaxFrameSizeEy");
#if !defined(MESH_UK_DARWIN25)
	IOReturn setPanicOnDoubleBuffer(bool enable)
	    __asm__("__ZN26IOThunderboltTransmitQueue22setPanicOnDoubleBufferEb");
#endif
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
	IOMemoryDescriptor *copyDeviceMemory()
	    __asm__("__ZN26IOThunderboltTransmitQueue16copyDeviceMemoryEv");
	IOMemoryDescriptor *copyDescriptorMemory()
	    __asm__("__ZN26IOThunderboltTransmitQueue20copyDescriptorMemoryEv");
	IOReturn submit(IOThunderboltTransmitCommand *cmd)
	    __asm__("__ZN26IOThunderboltTransmitQueue6submitEP28IOThunderboltTransmitCommand");
};

class IOThunderboltReceiveQueue : public OSObject {
public:
	static IOThunderboltReceiveQueue *withController(IOThunderboltController *ctrl)
	    __asm__("__ZN25IOThunderboltReceiveQueue14withControllerEP23IOThunderboltController");
	IOReturn setRingSize(uint32_t ringSize)
	    __asm__("__ZN25IOThunderboltReceiveQueue11setRingSizeEj");
	IOReturn enableRawMode(bool enable)
	    __asm__("__ZN25IOThunderboltReceiveQueue13enableRawModeEb");
	IOReturn enableE2EFlowControl(bool enable)
	    __asm__("__ZN25IOThunderboltReceiveQueue20enableE2EFlowControlEb");
	IOReturn setTxE2EHopID(uint16_t hopID)
	    __asm__("__ZN25IOThunderboltReceiveQueue13setTxE2EHopIDEt");
	IOReturn setFlags(uint32_t flags)
	    __asm__("__ZN25IOThunderboltReceiveQueue8setFlagsEj");
	IOReturn setQueueType(uint16_t qtype)
	    __asm__("__ZN25IOThunderboltReceiveQueue12setQueueTypeEt");
	IOReturn setInterruptStride(uint32_t stride)
	    __asm__("__ZN25IOThunderboltReceiveQueue18setInterruptStrideEj");
	IOReturn setMaxFrameSize(uint64_t maxBytes)
	    __asm__("__ZN25IOThunderboltReceiveQueue15setMaxFrameSizeEy");
	IOReturn setSOFPDFBitmask(uint16_t mask)
	    __asm__("__ZN25IOThunderboltReceiveQueue16setSOFPDFBitmaskEt");
	IOReturn setEOFPDFBitmask(uint16_t mask)
	    __asm__("__ZN25IOThunderboltReceiveQueue16setEOFPDFBitmaskEt");
#if !defined(MESH_UK_DARWIN25)
	IOReturn setPanicOnDoubleBuffer(bool enable)
	    __asm__("__ZN25IOThunderboltReceiveQueue22setPanicOnDoubleBufferEb");
#endif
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
	IOMemoryDescriptor *copyDeviceMemory()
	    __asm__("__ZN25IOThunderboltReceiveQueue16copyDeviceMemoryEv");
	IOMemoryDescriptor *copyDescriptorMemory()
	    __asm__("__ZN25IOThunderboltReceiveQueue20copyDescriptorMemoryEv");
	IOReturn submit(IOThunderboltReceiveCommand *cmd)
	    __asm__("__ZN25IOThunderboltReceiveQueue6submitEP27IOThunderboltReceiveCommand");
};

class IOThunderboltTransmitCommand : public OSObject {
public:
	static IOThunderboltTransmitCommand *withControllerAndQueue(
	    IOThunderboltController *ctrl, IOThunderboltTransmitQueue *q)
	    __asm__("__ZN28IOThunderboltTransmitCommand22withControllerAndQueueEP23IOThunderboltControllerP26IOThunderboltTransmitQueue");
	IOReturn setMemoryDescriptor(IOMemoryDescriptor *md)
	    __asm__("__ZN28IOThunderboltTransmitCommand19setMemoryDescriptorEP18IOMemoryDescriptor");
	IOReturn setOffset(uint64_t off)
	    __asm__("__ZN28IOThunderboltTransmitCommand9setOffsetEy");
	IOReturn setLength(uint64_t len)
	    __asm__("__ZN28IOThunderboltTransmitCommand9setLengthEy");
	IOReturn setSOF(uint8_t sof)
	    __asm__("__ZN28IOThunderboltTransmitCommand6setSOFEh");
	IOReturn setEOF(uint8_t eof)
	    __asm__("__ZN28IOThunderboltTransmitCommand6setEOFEh");
	IOReturn setCompletion(MeshTBCompletion comp)
	    __asm__("__ZN28IOThunderboltTransmitCommand13setCompletionENS_10CompletionE");
};

class IOThunderboltReceiveCommand : public OSObject {
public:
	static IOThunderboltReceiveCommand *withControllerAndQueue(
	    IOThunderboltController *ctrl, IOThunderboltReceiveQueue *q)
	    __asm__("__ZN27IOThunderboltReceiveCommand22withControllerAndQueueEP23IOThunderboltControllerP25IOThunderboltReceiveQueue");
	IOReturn setMemoryDescriptor(IOMemoryDescriptor *md)
	    __asm__("__ZN27IOThunderboltReceiveCommand19setMemoryDescriptorEP18IOMemoryDescriptor");
	IOReturn setOffset(uint64_t off)
	    __asm__("__ZN27IOThunderboltReceiveCommand9setOffsetEy");
	IOReturn setLength(uint64_t len)
	    __asm__("__ZN27IOThunderboltReceiveCommand9setLengthEy");
	IOReturn setCompletion(MeshTBCompletion comp)
	    __asm__("__ZN27IOThunderboltReceiveCommand13setCompletionENS_10CompletionE");
	uint64_t getReceivedLength()
	    __asm__("__ZN27IOThunderboltReceiveCommand17getReceivedLengthEv");
};

class IOThunderboltAbstractPath : public OSObject {
public:
	IOReturn setPathType(uint32_t pathType)
	    __asm__("__ZN25IOThunderboltAbstractPath11setPathTypeEj");
	IOReturn setActivationCompletion(MeshTBCompletion comp)
	    __asm__("__ZN25IOThunderboltAbstractPath23setActivationCompletionENS_10CompletionE");
	IOReturn setDeactivationCompletion(MeshTBCompletion comp)
	    __asm__("__ZN25IOThunderboltAbstractPath25setDeactivationCompletionENS_10CompletionE");
	IOReturn setIngressFlowControlEnable(uint32_t enable)
	    __asm__("__ZN25IOThunderboltAbstractPath27setIngressFlowControlEnableEj");
	IOReturn setEgressFlowControlEnable(uint32_t enable)
	    __asm__("__ZN25IOThunderboltAbstractPath26setEgressFlowControlEnableEj");
	IOReturn setIngressSharedBufferingEnable(uint32_t enable)
	    __asm__("__ZN25IOThunderboltAbstractPath31setIngressSharedBufferingEnableEj");
	IOReturn setEgressSharedBufferingEnable(uint32_t enable)
	    __asm__("__ZN25IOThunderboltAbstractPath30setEgressSharedBufferingEnableEj");
	IOReturn setPriority(uint32_t prio)
	    __asm__("__ZN25IOThunderboltAbstractPath11setPriorityEj");
	IOReturn setWeight(uint32_t weight)
	    __asm__("__ZN25IOThunderboltAbstractPath9setWeightEj");
	IOReturn setCounterEnable(uint32_t mask)
	    __asm__("__ZN25IOThunderboltAbstractPath16setCounterEnableEj");
	IOReturn setDropPacketEnable(uint32_t mask)
	    __asm__("__ZN25IOThunderboltAbstractPath19setDropPacketEnableEj");
	IOReturn setFlags(uint32_t flags)
	    __asm__("__ZN25IOThunderboltAbstractPath8setFlagsEj");
	IOReturn setInitialCredits(uint32_t credits)
	    __asm__("__ZN25IOThunderboltAbstractPath17setInitialCreditsEj");
	IOReturn setSourceInitialCredits(uint32_t credits)
	    __asm__("__ZN25IOThunderboltAbstractPath23setSourceInitialCreditsEj");
	IOReturn setDestinationInitialCredits(uint32_t credits)
	    __asm__("__ZN25IOThunderboltAbstractPath28setDestinationInitialCreditsEj");
	IOReturn setCreditOptions(uint32_t opts)
	    __asm__("__ZN25IOThunderboltAbstractPath16setCreditOptionsEj");
	IOReturn setNonFlowControlledCredits(uint32_t credits)
	    __asm__("__ZN25IOThunderboltAbstractPath27setNonFlowControlledCreditsEj");
};

class IOThunderboltPath : public IOThunderboltAbstractPath {
public:
	static IOThunderboltPath *withController(IOThunderboltController *ctrl)
	    __asm__("__ZN17IOThunderboltPath14withControllerEP23IOThunderboltController");
	IOReturn setSourcePort(IOThunderboltPort *port)
	    __asm__("__ZN17IOThunderboltPath13setSourcePortEP17IOThunderboltPort");
	IOReturn setDestinationPort(IOThunderboltPort *port)
	    __asm__("__ZN17IOThunderboltPath18setDestinationPortEP17IOThunderboltPort");
	IOReturn setSourceHopIDRange(IOThunderboltHopIDRange range)
	    __asm__("__ZN17IOThunderboltPath19setSourceHopIDRangeE23IOThunderboltHopIDRange");
	IOReturn setDestinationHopIDRange(IOThunderboltHopIDRange range)
	    __asm__("__ZN17IOThunderboltPath24setDestinationHopIDRangeE23IOThunderboltHopIDRange");
	IOReturn setRoutingOptions(uint32_t opts)
	    __asm__("__ZN17IOThunderboltPath17setRoutingOptionsEj");
	IOReturn allocate()
	    __asm__("__ZN17IOThunderboltPath8allocateEv");
	IOReturn deallocate()
	    __asm__("__ZN17IOThunderboltPath10deallocateEv");
	IOReturn activate()
	    __asm__("__ZN17IOThunderboltPath8activateEv");
	IOReturn deactivate(bool force)
	    __asm__("__ZN17IOThunderboltPath10deactivateEb");
	uint16_t getAllocatedSourceHopID()
	    __asm__("__ZN17IOThunderboltPath23getAllocatedSourceHopIDEv");
	uint16_t getAllocatedDestinationHopID()
	    __asm__("__ZN17IOThunderboltPath28getAllocatedDestinationHopIDEv");
	uint32_t getInitialCreditsForPathTableIndex(int idx)
	    __asm__("__ZN17IOThunderboltPath34getInitialCreditsForPathTableIndexEi");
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
	kMeshUKSelPathOpen = 9,
	kMeshUKSelWirePrep = 10,
	kMeshUKSelWirePostRx = 11,
	kMeshUKSelWireSendTx = 12,
	kMeshUKSelWirePoll = 13,
	kMeshUKSelArenaPin = 14,
	kMeshUKSelRingStart = 15,
	kMeshUKSelArenaPinExtent = 16,
	kMeshUKSelCaps = 17,
	kMeshUKSelArenaUnpin = 18,
	kMeshUKSelCount = 19,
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
	IOThunderboltController *copyThunderboltControllerBounded(uint64_t target) const;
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
	IOReturn clientMemoryForType(UInt32 type, IOOptionBits *options,
	                             IOMemoryDescriptor **memory) APPLE_KEXT_OVERRIDE;
	IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
	                        IOExternalMethodDispatch *dispatch, OSObject *target,
	                        void *reference) APPLE_KEXT_OVERRIDE;

private:
	struct MeshUKArenaExtent {
		IOMemoryDescriptor *txMD;
		IOMemoryDescriptor *rxMD;
		IODMACommand *txDMA;
		IODMACommand *rxDMA;
		IOMapper *txMapper;
		IOMapper *rxMapper;
		uint64_t bytes;
	};

	static void destroyArenaExtent(MeshUKArenaExtent &ext);
	void releaseDirectMappingsLockedSafe();
	void releaseRingsLockedSafe();
	void releaseWireCmdsLockedSafe();
	void releasePathsLockedSafe(uint32_t mask = 3u);
	void unpinArenaSlotLockedSafe(uint32_t slot);
	void unpinArenaLockedSafe();
	IOReturn pinArenaSlot(uint32_t slot, uint64_t va, uint64_t len,
	                      uint64_t *outTxIova, uint64_t *outRxIova, uint64_t *outSegs);
	void unpinBufferLockedSafe();
	void detachEventsLockedSafe();
	void quiesceSession();

	static void sOnTxEventSignaled(OSObject *target, IOSurfaceSharedEvent *event,
	                               uint64_t value, uint64_t replyValue);
	static void sOnGpuDoorbellTx(OSObject *target, IOSurfaceSharedEvent *event,
	                             uint64_t value, uint64_t txLen);
	static void sOnPathActivate(void *target, void *param, IOReturn status, void *obj);
	static void sOnPathDeactivate(void *target, void *param, IOReturn status, void *obj);
	static void sOnTxCmdComplete(void *target, void *param, IOReturn status, void *obj);
	static void sOnRxCmdComplete(void *target, void *param, IOReturn status, void *obj);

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
	static IOReturn sPathOpen(MeshUKProbeUserClient *target, void *ref,
	                          IOExternalMethodArguments *args);
	static IOReturn sWirePrep(MeshUKProbeUserClient *target, void *ref,
	                          IOExternalMethodArguments *args);
	static IOReturn sWirePostRx(MeshUKProbeUserClient *target, void *ref,
	                            IOExternalMethodArguments *args);
	static IOReturn sWireSendTx(MeshUKProbeUserClient *target, void *ref,
	                            IOExternalMethodArguments *args);
	static IOReturn sWirePoll(MeshUKProbeUserClient *target, void *ref,
	                          IOExternalMethodArguments *args);
	static IOReturn sArenaPin(MeshUKProbeUserClient *target, void *ref,
	                          IOExternalMethodArguments *args);
	static IOReturn sRingStart(MeshUKProbeUserClient *target, void *ref,
	                           IOExternalMethodArguments *args);
	static IOReturn sArenaPinExtent(MeshUKProbeUserClient *target, void *ref,
	                                IOExternalMethodArguments *args);
	static IOReturn sCaps(MeshUKProbeUserClient *target, void *ref,
	                      IOExternalMethodArguments *args);
	static IOReturn sArenaUnpin(MeshUKProbeUserClient *target, void *ref,
	                            IOExternalMethodArguments *args);

	static const IOExternalMethodDispatch sMethods[kMeshUKSelCount];

	MeshUKProbe *fProvider {nullptr};
	task_t fTask {nullptr};
	IOLock *fSessionLock {nullptr};
	bool fQuiesced {false};
	volatile SInt32 fInflightDoorbell {0};

	// Stage 2/4 NHI TX/RX ring state (strictly torn down BEFORE DART unmap in quiesceSession / clientDied).
	IOThunderboltController *fRingCtrl {nullptr};
	IOThunderboltTransmitQueue *fTxQueue {nullptr};
	IOThunderboltReceiveQueue *fRxQueue {nullptr};
	uint16_t fTxHopID {0};
	uint16_t fRxHopID {0};
	uint32_t fRingSize {0};
	bool fDirectMode {false};
	bool fRingsStarted {false};

	// Stage 4 Direct-NHI EL0-mappable descriptor rings & per-ring MMIO doorbells.
	// Revoked via IOUserClient::removeMappingForDescriptor() BEFORE stopping rings or unmapping DART.
	IOMemoryDescriptor *fTxDescMem {nullptr};
	IOMemoryDescriptor *fTxDevMem {nullptr};
	IOMemoryDescriptor *fRxDescMem {nullptr};
	IOMemoryDescriptor *fRxDevMem {nullptr};
	uint32_t fDirectMappedMask {0};

	// Stage 4 persistent multi-extent per-ring DART arena mappings (up to 32 x 1 GiB contiguous windows).
	MeshUKArenaExtent fArenaExtents[MESH_UK_MAX_ARENA_EXTENTS] {};
	uint64_t fArenaTotalBytes {0};

	// Stage 3 XDomain wire paths + raw TX/RX command + shared GPU memory descriptors.
	IOThunderboltPath *fTxPath {nullptr};
	IOThunderboltPath *fRxPath {nullptr};
	volatile SInt32 fTxPathActDone {0};
	volatile SInt32 fRxPathActDone {0};
	volatile SInt32 fTxPathDeactDone {0};
	volatile SInt32 fRxPathDeactDone {0};
	volatile SInt32 fTxPathCancel {0};
	volatile SInt32 fRxPathCancel {0};
	volatile SInt32 fTxActInflight {0};
	volatile SInt32 fRxActInflight {0};
	volatile IOReturn fTxPathStatus {kIOReturnNotReady};
	volatile IOReturn fRxPathStatus {kIOReturnNotReady};

	IOMemoryDescriptor *fWireTxMD {nullptr};
	IOMemoryDescriptor *fWireRxMD {nullptr};
	uint64_t fWireBufBytes {0};
	IOThunderboltTransmitCommand *fWireTxCmds[MESH_UK_WIRE_POOL] {nullptr};
	IOThunderboltReceiveCommand *fWireRxCmds[MESH_UK_WIRE_POOL] {nullptr};
	uint64_t fWireRxSignalVals[MESH_UK_WIRE_POOL] {0};
	volatile uint64_t fWireTxDone {0};
	volatile uint64_t fWireRxDone {0};
	volatile uint64_t fWireLastRxBytes {0};
	volatile IOReturn fWireLastRxStatus {kIOReturnSuccess};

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

static volatile SInt64 gMeshUKGlobalPinnedBytes = 0;

bool MeshUKProbe::checkAllowedOSBuild() const {
	IORegistryEntry *root = IORegistryEntry::getRegistryRoot();
	if (!root) {
		return false;
	}
	OSObject *prop = root->copyProperty("OS Build Version");
	OSString *str = OSDynamicCast(OSString, prop);
	const bool ok = (str != nullptr) &&
#if defined(MESH_UK_DARWIN25)
	                str->isEqualTo("25F80");
#else
	                (str->isEqualTo(MESH_UK_ALLOWED_BUILD) ||
	                 str->isEqualTo("26A425"));
#endif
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
	IOService::stop(provider);
}

void MeshUKProbe::free() {
	if (fStateLock) {
		IOLockFree(fStateLock);
		fStateLock = nullptr;
	}
	IOService::free();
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

IOThunderboltController *MeshUKProbe::copyThunderboltControllerBounded(uint64_t target) const {
	if (!fBuildAllowed) {
		return nullptr;
	}
	if (target == 99ULL) {
		// Deterministic lookup of the live TB4 controller hosting an active RDMA peer cable.
		OSDictionary *pm = IOService::serviceMatching("AppleThunderboltRDMAPeerInterface");
		if (!pm) {
			return nullptr;
		}
		IOService *peer = IOService::copyMatchingService(pm);
		OSSafeReleaseNULL(pm);
		if (!peer) {
			return nullptr;
		}
		IOThunderboltController *found = nullptr;
		IORegistryEntry *cur = peer;
		uint32_t hops = 0u;
		while (cur && hops < 12u) {
			if (cur->metaCast("IOThunderboltController")) {
				cur->retain();
				found = reinterpret_cast<IOThunderboltController *>(cur);
				break;
			}
			cur = cur->getParentEntry(gIOServicePlane);
			hops++;
		}
		peer->release();
		return found;
	}
	const bool matchRegID = (target >= 0x100000000ULL);
	if (!matchRegID && target >= 4ULL) {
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
		IOService *svc = OSDynamicCast(IOService, obj);
		if (svc) {
			const bool hit = matchRegID ? (svc->getRegistryEntryID() == target) : (static_cast<uint64_t>(idx) == target);
			if (hit) {
				svc->retain();
				found = reinterpret_cast<IOThunderboltController *>(svc);
				break;
			}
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
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sRingAlloc, 4, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sRingFree, 0, 0, 1, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sPathOpen, 4, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sWirePrep, 3, 0, 2, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sWirePostRx, 4, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sWireSendTx, 4, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sWirePoll, 0, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sArenaPin, 2, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sRingStart, 0, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sArenaPinExtent, 3, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sCaps, 0, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sArenaUnpin, 0, 0, 1, 0 },
};

bool MeshUKProbeUserClient::initWithTask(task_t owningTask, void *securityToken, uint32_t type,
                                         OSDictionary *properties) {
	if (!IOUserClient::initWithTask(owningTask, securityToken, type, properties)) {
		return false;
	}
	fTask = owningTask;
	fSessionLock = IOLockAlloc();
	if (!fSessionLock) {
		return false;
	}
	// Activate XNU IOUserClient default rwlock on `this` (is_io_service_open_extended checks uc->getProperty, not provider).
	setProperty("IOUserClientDefaultLocking", kOSBooleanTrue);
	setProperty("IOUserClientDefaultLockingSetProperties", kOSBooleanTrue);
	setProperty("IOUserClientDefaultLockingSingleThreadExternalMethod", kOSBooleanTrue);
	return true;
}

bool MeshUKProbeUserClient::start(IOService *provider) {
	fProvider = OSDynamicCast(MeshUKProbe, provider);
	if (!fProvider || !IOUserClient::start(provider)) {
		return false;
	}
	fProvider->transitionState(kMeshUKLive);
	return true;
}

void MeshUKProbeUserClient::releaseDirectMappingsLockedSafe() {
	IOMemoryDescriptor *descs[4] = {nullptr, nullptr, nullptr, nullptr};

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		descs[0] = fTxDescMem;
		descs[1] = fTxDevMem;
		descs[2] = fRxDescMem;
		descs[3] = fRxDevMem;
		fTxDescMem = nullptr;
		fTxDevMem = nullptr;
		fRxDescMem = nullptr;
		fRxDevMem = nullptr;
		fDirectMappedMask = 0;
		IOLockUnlock(fSessionLock);
	}
	// K4: revoke every EL0 IOMemoryMap BEFORE stopping NHI rings or unmapping DART.
	for (uint32_t i = 0; i < 4u; i++) {
		IOMemoryDescriptor *md = descs[i];
		if (!md) {
			continue;
		}
		uint32_t mIter = 0;
		while (mIter < MESH_UK_MAX_ITER) {
			IOMemoryMap *m = this->removeMappingForDescriptor(md);
			if (!m) {
				break;
			}
			m->unmap();
			m->release();
			mIter++;
		}
		md->release();
	}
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
		fDirectMode = false;
		fRingsStarted = false;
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

void MeshUKProbeUserClient::destroyArenaExtent(MeshUKArenaExtent &ext) {
	// Strict DART teardown order (K4): clearMemoryDescriptor -> complete -> release.
	if (ext.txDMA) {
		ext.txDMA->clearMemoryDescriptor();
		ext.txDMA->release();
		ext.txDMA = nullptr;
	}
	if (ext.rxDMA) {
		ext.rxDMA->clearMemoryDescriptor();
		ext.rxDMA->release();
		ext.rxDMA = nullptr;
	}
	if (ext.txMD) {
		ext.txMD->complete(kIODirectionInOut);
		ext.txMD->release();
		ext.txMD = nullptr;
	}
	if (ext.rxMD) {
		ext.rxMD->complete(kIODirectionInOut);
		ext.rxMD->release();
		ext.rxMD = nullptr;
	}
	if (ext.txMapper) {
		ext.txMapper->release();
		ext.txMapper = nullptr;
	}
	if (ext.rxMapper) {
		ext.rxMapper->release();
		ext.rxMapper = nullptr;
	}
	ext.bytes = 0;
}

void MeshUKProbeUserClient::unpinArenaSlotLockedSafe(uint32_t slot) {
	if (slot >= MESH_UK_MAX_ARENA_EXTENTS) {
		return;
	}
	MeshUKArenaExtent ext = {};
	if (fSessionLock) {
		IOLockLock(fSessionLock);
		ext = fArenaExtents[slot];
		fArenaExtents[slot] = {};
		if (fArenaTotalBytes >= ext.bytes) {
			fArenaTotalBytes -= ext.bytes;
		} else {
			fArenaTotalBytes = 0;
		}
		IOLockUnlock(fSessionLock);
	}
	if (ext.bytes > 0) {
		OSAddAtomic64(-static_cast<SInt64>(ext.bytes), &gMeshUKGlobalPinnedBytes);
	}
	destroyArenaExtent(ext);
}

void MeshUKProbeUserClient::unpinArenaLockedSafe() {
	for (uint32_t i = 0; i < MESH_UK_MAX_ARENA_EXTENTS; i++) {
		unpinArenaSlotLockedSafe(i);
	}
}

void MeshUKProbeUserClient::unpinBufferLockedSafe() {
	IODMACommand *dma = nullptr;
	IOMemoryDescriptor *md = nullptr;
	IOMapper *mapper = nullptr;

	uint64_t prevBytes = 0;

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		dma = fPinnedDMA;
		md = fPinnedMD;
		mapper = fPinnedMapper;
		prevBytes = fPinnedBytes;
		fPinnedDMA = nullptr;
		fPinnedMD = nullptr;
		fPinnedMapper = nullptr;
		fPinnedBytes = 0;
		IOLockUnlock(fSessionLock);
	}
	if (prevBytes > 0) {
		OSAddAtomic64(-static_cast<SInt64>(prevBytes), &gMeshUKGlobalPinnedBytes);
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

void MeshUKProbeUserClient::releaseWireCmdsLockedSafe() {
	IOThunderboltTransmitCommand *txCmds[MESH_UK_WIRE_POOL] = {nullptr};
	IOThunderboltReceiveCommand *rxCmds[MESH_UK_WIRE_POOL] = {nullptr};
	IOMemoryDescriptor *txMD = nullptr;
	IOMemoryDescriptor *rxMD = nullptr;

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		for (uint32_t i = 0; i < MESH_UK_WIRE_POOL; i++) {
			txCmds[i] = fWireTxCmds[i];
			rxCmds[i] = fWireRxCmds[i];
			fWireTxCmds[i] = nullptr;
			fWireRxCmds[i] = nullptr;
			fWireRxSignalVals[i] = 0;
		}
		txMD = fWireTxMD;
		rxMD = fWireRxMD;
		fWireTxMD = nullptr;
		fWireRxMD = nullptr;
		fWireBufBytes = 0;
		IOLockUnlock(fSessionLock);
	}
	for (uint32_t i = 0; i < MESH_UK_WIRE_POOL; i++) {
		if (txCmds[i]) {
			txCmds[i]->setMemoryDescriptor(nullptr);
			txCmds[i]->release();
		}
		if (rxCmds[i]) {
			rxCmds[i]->setMemoryDescriptor(nullptr);
			rxCmds[i]->release();
		}
	}
	if (txMD) {
		txMD->complete(kIODirectionOut);
		txMD->release();
	}
	if (rxMD) {
		rxMD->complete(kIODirectionIn);
		rxMD->release();
	}
}

void MeshUKProbeUserClient::releasePathsLockedSafe(uint32_t mask) {
	IOThunderboltPath *txp = nullptr;
	IOThunderboltPath *rxp = nullptr;

	if (fSessionLock) {
		IOLockLock(fSessionLock);
		if (mask & 1u) {
			txp = fTxPath;
			fTxPath = nullptr;
		}
		if (mask & 2u) {
			rxp = fRxPath;
			fRxPath = nullptr;
		}
		IOLockUnlock(fSessionLock);
	}
	// Transfer ownership of txp/rxp and a retain of `this` into sOnPathDeactivate so
	// async IOThunderboltPath::completeDeactivation can NEVER UAF (ARMv9 MTE safe).
	if (txp) {
		fTxPathDeactDone = 0;
		this->retain();
		if (txp->deactivate(false) != kIOReturnSuccess) {
			txp->setDeactivationCompletion({nullptr, nullptr, nullptr});
			txp->deallocate();
			txp->release();
			this->release();
			fTxPathDeactDone = 1;
		} else {
			uint32_t iter = 0;
			while (fTxPathDeactDone == 0 && iter < 50u) {
				IOSleep(10);
				iter++;
			}
		}
	}
	if (rxp) {
		fRxPathDeactDone = 0;
		this->retain();
		if (rxp->deactivate(false) != kIOReturnSuccess) {
			rxp->setDeactivationCompletion({nullptr, nullptr, nullptr});
			rxp->deallocate();
			rxp->release();
			this->release();
			fRxPathDeactDone = 1;
		} else {
			uint32_t iter = 0;
			while (fRxPathDeactDone == 0 && iter < 50u) {
				IOSleep(10);
				iter++;
			}
		}
	}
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
	// Cancel GPU doorbell listeners first so no new EL1 submit can start, then drain inflight doorbell.
	detachEventsLockedSafe();
	uint32_t drainIter = 0;
	while (fInflightDoorbell > 0 && drainIter < 20u) {
		IOSleep(1);
		drainIter++;
	}
	// K4/K10: revoke EL0 ring+MMIO mappings FIRST, then quiesce & deallocate NHI rings
	// BEFORE unmapping wire MDs, paths, or DART arena/buffer mappings.
	releaseDirectMappingsLockedSafe();
	releaseRingsLockedSafe();
	releaseWireCmdsLockedSafe();
	releasePathsLockedSafe(3u);
	unpinArenaLockedSafe();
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

IOReturn MeshUKProbeUserClient::clientMemoryForType(UInt32 type, IOOptionBits *options,
                                                    IOMemoryDescriptor **memory) {
	if (!options || !memory || type > 3u) {
		return kIOReturnBadArgument;
	}
	IOMemoryDescriptor *md = nullptr;
	IOOptionBits opt = kIOMapDefaultCache;
	IOReturn status = kIOReturnNotReady;
	if (fSessionLock) {
		IOLockLock(fSessionLock);
		if (!fQuiesced && fDirectMode && fRingsStarted) {
			const uint32_t bit = (1u << type);
			if (fDirectMappedMask & bit) {
				status = kIOReturnExclusiveAccess;
			} else {
				if (type == 0u) {
					md = fTxDescMem;
					opt = kIOMapDefaultCache;
				} else if (type == 1u) {
					md = fTxDevMem;
					opt = kIOMapInhibitCache;
				} else if (type == 2u) {
					md = fRxDescMem;
					opt = kIOMapDefaultCache;
				} else {
					md = fRxDevMem;
					opt = kIOMapInhibitCache;
				}
				if (md) {
					md->retain();
					fDirectMappedMask |= bit;
					status = kIOReturnSuccess;
				}
			}
		}
		IOLockUnlock(fSessionLock);
	}
	if (!md) {
		return status;
	}
	*options = opt;
	*memory = md;
	return kIOReturnSuccess;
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

void MeshUKProbeUserClient::sOnGpuDoorbellTx(OSObject *target, IOSurfaceSharedEvent *event,
                                             uint64_t value, uint64_t packedSlotLen) {
	MeshUKProbeUserClient *self = OSDynamicCast(MeshUKProbeUserClient, target);
	if (!self || !self->fSessionLock) {
		return;
	}
	const uint32_t slot = static_cast<uint32_t>((packedSlotLen >> 32) & 0xFFFFFFFFu);
	const uint64_t txLen = packedSlotLen & 0xFFFFFFFFULL;
	if (slot >= MESH_UK_WIRE_POOL) {
		return;
	}
	OSIncrementAtomic(&self->fInflightDoorbell);
	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltTransmitCommand *txCmd = nullptr;
	uint64_t maxBytes = 0;
	IOLockLock(self->fSessionLock);
	if (!self->fQuiesced && self->fTxQueue && self->fWireTxCmds[slot]) {
		txq = self->fTxQueue;
		txCmd = self->fWireTxCmds[slot];
		maxBytes = self->fWireBufBytes;
		txq->retain();
		txCmd->retain();
	}
	IOLockUnlock(self->fSessionLock);
	const uint64_t txOff = static_cast<uint64_t>(slot) * 4096ULL;
	if (txq && txCmd && txLen > 0 && txOff + txLen <= maxBytes && (txLen & 3ULL) == 0ULL) {
		txCmd->setOffset(txOff);
		txCmd->setLength(txLen);
		txCmd->setSOF(1);
		txCmd->setEOF(2);
		txq->submit(txCmd);
		OSIncrementAtomic64(reinterpret_cast<volatile SInt64 *>(&self->fCallbacksFired));
	}
	OSSafeReleaseNULL(txCmd);
	OSSafeReleaseNULL(txq);
	OSDecrementAtomic(&self->fInflightDoorbell);
}

void MeshUKProbeUserClient::sOnPathActivate(void *target, void *param, IOReturn status, void *obj) {
	MeshUKProbeUserClient *self = static_cast<MeshUKProbeUserClient *>(target);
	if (!self) {
		return;
	}
	bool cancelled = false;
	if (self->fSessionLock) {
		IOLockLock(self->fSessionLock);
		if (param == nullptr) {
			self->fTxPathStatus = status;
			self->fTxPathActDone = 1;
			self->fTxActInflight = 0;
			cancelled = (self->fTxPathCancel != 0);
		} else {
			self->fRxPathStatus = status;
			self->fRxPathActDone = 1;
			self->fRxActInflight = 0;
			cancelled = (self->fRxPathCancel != 0);
		}
		IOLockUnlock(self->fSessionLock);
	} else {
		if (param == nullptr) {
			self->fTxPathStatus = status;
			self->fTxActInflight = 0;
			OSIncrementAtomic(&self->fTxPathActDone);
		} else {
			self->fRxPathStatus = status;
			self->fRxActInflight = 0;
			OSIncrementAtomic(&self->fRxPathActDone);
		}
	}
	if (cancelled) {
		IOThunderboltPath *p = static_cast<IOThunderboltPath *>(obj);
		if (p) {
			if (status == kIOReturnSuccess) {
				self->retain();
				if (p->deactivate(false) != kIOReturnSuccess) {
					p->setDeactivationCompletion({nullptr, nullptr, nullptr});
					p->deallocate();
					p->release();
					self->release();
				}
			} else {
				p->setDeactivationCompletion({nullptr, nullptr, nullptr});
				p->deallocate();
				p->release();
			}
		}
	}
	self->release();
}

void MeshUKProbeUserClient::sOnPathDeactivate(void *target, void *param, IOReturn status, void *obj) {
	MeshUKProbeUserClient *self = static_cast<MeshUKProbeUserClient *>(target);
	IOThunderboltPath *p = static_cast<IOThunderboltPath *>(obj);
	if (p) {
		p->deallocate();
		p->release();
	}
	if (!self) {
		return;
	}
	if (param == nullptr) {
		OSIncrementAtomic(&self->fTxPathDeactDone);
	} else {
		OSIncrementAtomic(&self->fRxPathDeactDone);
	}
	self->release();
}

void MeshUKProbeUserClient::sOnTxCmdComplete(void *target, void *param, IOReturn status, void *obj) {
	MeshUKProbeUserClient *self = static_cast<MeshUKProbeUserClient *>(target);
	if (!self || status != kIOReturnSuccess) {
		return;
	}
	OSIncrementAtomic64(reinterpret_cast<volatile SInt64 *>(&self->fWireTxDone));
}

void MeshUKProbeUserClient::sOnRxCmdComplete(void *target, void *param, IOReturn status, void *obj) {
	MeshUKProbeUserClient *self = static_cast<MeshUKProbeUserClient *>(target);
	if (!self) {
		return;
	}
	const uint32_t slot = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(param));
	self->fWireLastRxStatus = status;
	if (status != kIOReturnSuccess) {
		return;
	}
	IOThunderboltReceiveCommand *rxCmd = static_cast<IOThunderboltReceiveCommand *>(obj);
	if (rxCmd) {
		self->fWireLastRxBytes = rxCmd->getReceivedLength();
	}
	OSIncrementAtomic64(reinterpret_cast<volatile SInt64 *>(&self->fWireRxDone));

	IOSurfaceSharedEvent *rxEv = nullptr;
	uint64_t sigVal = 0;
	if (self->fSessionLock && slot < MESH_UK_WIRE_POOL) {
		IOLockLock(self->fSessionLock);
		if (!self->fQuiesced && self->fRxEvent && self->fWireRxSignalVals[slot] != 0) {
			rxEv = self->fRxEvent;
			sigVal = self->fWireRxSignalVals[slot];
			self->fWireRxSignalVals[slot] = 0;
			rxEv->retain();
		}
		IOLockUnlock(self->fSessionLock);
	}
	if (rxEv) {
		rxEv->signalCompleted(sigVal);
		rxEv->release();
	}
}

IOReturn MeshUKProbeUserClient::sStatus(MeshUKProbeUserClient *target, void *ref,
                                        IOExternalMethodArguments *args) {
	if (!target || !target->fProvider || !args) {
		return kIOReturnBadArgument;
	}
	const SInt64 gp = OSAddAtomic64(0, &gMeshUKGlobalPinnedBytes);
	args->scalarOutput[0] = target->fProvider->meshState();
	args->scalarOutput[1] = target->fProvider->isBuildAllowed() ? 1ULL : 0ULL;
	args->scalarOutput[2] = target->fCallbacksFired;
	args->scalarOutput[3] = (gp > 0) ? static_cast<uint64_t>(gp) : 0ULL;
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

	if (totalMapped != len) {
		dma->clearMemoryDescriptor();
		dma->release();
		md->complete(kIODirectionInOut);
		md->release();
		mapper->release();
		return kIOReturnNotAligned;
	}

	bool quiesced = false;
	IOLockLock(target->fSessionLock);
	quiesced = target->fQuiesced;
	if (!quiesced) {
		target->fPinnedMD = md;
		target->fPinnedDMA = dma;
		target->fPinnedMapper = mapper;
		target->fPinnedBytes = totalMapped;
		OSAddAtomic64(static_cast<SInt64>(totalMapped), &gMeshUKGlobalPinnedBytes);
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
	const uint64_t ctrlSel = args->scalarInput[0];
	const uint64_t rawRingSize = args->scalarInput[1];
	const uint32_t ringFlags = static_cast<uint32_t>(args->scalarInput[2]);
	const uint64_t rawMaxFrame = args->scalarInput[3];
	const uint64_t maxFrame = (rawMaxFrame == 0ULL) ? 4096ULL : rawMaxFrame;
	const bool ctrlOk = (ctrlSel < 16ULL || ctrlSel == 99ULL || ctrlSel >= 0x100000000ULL);
	if (!ctrlOk || rawRingSize < 8ULL || rawRingSize > 4096ULL || (rawRingSize & (rawRingSize - 1ULL)) != 0ULL ||
	    maxFrame < 256ULL || maxFrame > 4096ULL || (maxFrame & 3ULL) != 0ULL) {
		return kIOReturnBadArgument;
	}
	const uint32_t ringSize = static_cast<uint32_t>(rawRingSize);
	if (target->fSessionLock) {
		IOLockLock(target->fSessionLock);
		const bool alreadyQuiesced = target->fQuiesced;
		IOLockUnlock(target->fSessionLock);
		if (alreadyQuiesced) {
			return kIOReturnAborted;
		}
	}
	target->releaseDirectMappingsLockedSafe();
	target->releaseRingsLockedSafe();
	target->releaseWireCmdsLockedSafe();
	target->releasePathsLockedSafe(3u);
	target->unpinArenaLockedSafe();

	IOThunderboltController *ctrl = target->fProvider->copyThunderboltControllerBounded(ctrlSel);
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

	const bool rawMode = (ringFlags & 1u) != 0u;
	const bool e2eFC = (ringFlags & 2u) != 0u;
	const bool allPDFs = (ringFlags & 4u) != 0u;
	const bool directMode = (ringFlags & 8u) != 0u;
	const bool deferStart = (ringFlags & 16u) != 0u;

#if !defined(MESH_UK_DARWIN25)
	// K4: mandatory setPanicOnDoubleBuffer(false) before allocate/start.
	txq->setPanicOnDoubleBuffer(false);
	rxq->setPanicOnDoubleBuffer(false);
#endif
	txq->setRingSize(ringSize);
	rxq->setRingSize(ringSize);
	txq->enableRawMode(rawMode);
	rxq->enableRawMode(rawMode);
	txq->setMaxFrameSize(maxFrame);
	rxq->setMaxFrameSize(maxFrame);
	if (directMode) {
		// Exact AppleThunderboltRDMA user-mapped polled NHI ring configuration (IE=0, zero IRQs).
		txq->setFlags(0x8u);
		rxq->setFlags(0x8u);
		txq->setQueueType(2u);
		rxq->setQueueType(2u);
		txq->setInterruptStride(32u);
		rxq->setInterruptStride(32u);
		txq->enableE2EFlowControl(e2eFC);
		rxq->setSOFPDFBitmask(static_cast<uint16_t>(0x2u));
		rxq->setEOFPDFBitmask(static_cast<uint16_t>(0xCu));
	} else {
		rxq->setSOFPDFBitmask(allPDFs ? static_cast<uint16_t>(0xFFFFu) : static_cast<uint16_t>(1u << 1));
		rxq->setEOFPDFBitmask(allPDFs ? static_cast<uint16_t>(0xFFFFu) : static_cast<uint16_t>(1u << 2));
	}

	IOReturn kr = txq->allocate();
	if (kr != kIOReturnSuccess) {
		txq->release();
		rxq->release();
		ctrl->release();
		return kr;
	}
	uint16_t preTxHop = 0;
	txq->getHopID(&preTxHop);
	rxq->enableE2EFlowControl(e2eFC);
	if (e2eFC) {
		rxq->setTxE2EHopID(preTxHop);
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

	IOMemoryDescriptor *txDesc = nullptr;
	IOMemoryDescriptor *rxDesc = nullptr;
	IOMemoryDescriptor *txDev = nullptr;
	IOMemoryDescriptor *rxDev = nullptr;
	uint64_t txDescBytes = 0, rxDescBytes = 0;

	if (!deferStart) {
		kr = txq->start();
		if (kr != kIOReturnSuccess) {
			txq->shutdown();
			txq->deallocate();
			txq->release();
			rxq->shutdown();
			rxq->deallocate();
			rxq->release();
			ctrl->release();
			return kr;
		}
		kr = rxq->start();
		if (kr != kIOReturnSuccess) {
			txq->stop();
			txq->closeGate();
			txq->completeAllCommands(kIOReturnAborted);
			txq->openGate();
			txq->shutdown();
			txq->deallocate();
			txq->release();
			rxq->shutdown();
			rxq->deallocate();
			rxq->release();
			ctrl->release();
			return kr;
		}
		txDesc = txq->copyDescriptorMemory();
		rxDesc = rxq->copyDescriptorMemory();
		if (directMode) {
			txDev = txq->copyDeviceMemory();
			rxDev = rxq->copyDeviceMemory();
			if (!txDesc || !rxDesc || !txDev || !rxDev) {
				OSSafeReleaseNULL(txDesc);
				OSSafeReleaseNULL(rxDesc);
				OSSafeReleaseNULL(txDev);
				OSSafeReleaseNULL(rxDev);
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
				return kIOReturnNoResources;
			}
		}
		if (txDesc) txDescBytes = txDesc->getLength();
		if (rxDesc) rxDescBytes = rxDesc->getLength();
	}

	uint16_t txHop = 0, rxHop = 0;
	txq->getHopID(&txHop);
	rxq->getHopID(&rxHop);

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
		target->fDirectMode = directMode;
		target->fRingsStarted = !deferStart;
		if (directMode && !deferStart) {
			target->fTxDescMem = txDesc;
			target->fTxDevMem = txDev;
			target->fRxDescMem = rxDesc;
			target->fRxDevMem = rxDev;
			txDesc = nullptr;
			txDev = nullptr;
			rxDesc = nullptr;
			rxDev = nullptr;
		}
	}
	IOLockUnlock(target->fSessionLock);

	OSSafeReleaseNULL(txDesc);
	OSSafeReleaseNULL(txDev);
	OSSafeReleaseNULL(rxDesc);
	OSSafeReleaseNULL(rxDev);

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
	target->releaseDirectMappingsLockedSafe();
	target->releaseRingsLockedSafe();
	target->releaseWireCmdsLockedSafe();
	target->releasePathsLockedSafe(3u);
	target->unpinArenaLockedSafe();
	args->scalarOutput[0] = 1ULL;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sPathOpen(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const int portNum = static_cast<int>(args->scalarInput[0]);
	const uint16_t wireTxHop = static_cast<uint16_t>(args->scalarInput[1]);
	const uint16_t wireRxHop = static_cast<uint16_t>(args->scalarInput[2]);
	const uint64_t cfg = args->scalarInput[3];
	const uint32_t phaseMode = static_cast<uint32_t>((cfg >> 48) & 0x3ULL); // 0=both, 1=TX only, 2=RX only
	if (portNum < 1 || portNum > 16 || wireTxHop < 8u || wireTxHop > 63u || wireRxHop < 8u || wireRxHop > 63u ||
	    phaseMode > 2u) {
		return kIOReturnBadArgument;
	}

	// Verified defaults from KDK 26B131 IOThunderboltXDomain*Path::localMask(0x2) & getInitialCreditsForPathTableIndex:
	//   TX (NHI -> Port@1): IngressFC=0x1, EgressFC=0x4, IngressSB=0x0, EgressSB=0x4
	//   RX (Port@1 -> NHI): IngressFC=0x1, EgressFC=0x0, IngressSB=0x1, EgressSB=0x0
	//   creditOptions=0x4 (pull silicon "Max HI" credits), initialCredits=16 fallback, pathType=6 ("Max HI").
	const bool useDefaults = ((cfg & 0xFFFFFFFFFFFFULL) == 0ULL);
	const bool doTx = (phaseMode == 0u || phaseMode == 1u);
	const bool doRx = (phaseMode == 0u || phaseMode == 2u);

	{
		bool busy = false;
		bool alreadyQuiesced = false;
		IOLockLock(target->fSessionLock);
		alreadyQuiesced = target->fQuiesced;
		busy = (target->fTxActInflight != 0) || (target->fRxActInflight != 0);
		IOLockUnlock(target->fSessionLock);
		if (alreadyQuiesced) {
			return kIOReturnAborted;
		}
		if (busy) {
			return kIOReturnBusy;
		}
	}

	target->releasePathsLockedSafe((doTx ? 1u : 0u) | (doRx ? 2u : 0u));

	IOThunderboltController *ctrl = nullptr;
	uint16_t txHop = 0, rxHop = 0;
	bool directMode = false;
	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fRingCtrl && target->fTxQueue && target->fRxQueue) {
		ctrl = target->fRingCtrl;
		txHop = target->fTxHopID;
		rxHop = target->fRxHopID;
		directMode = target->fDirectMode;
		ctrl->retain();
	}
	IOLockUnlock(target->fSessionLock);
	if (!ctrl) {
		return kIOReturnNotReady;
	}

	const bool rdmaDefaults = (useDefaults && directMode);
	const uint32_t txInFC = rdmaDefaults ? 0x7u : (useDefaults ? 0x1u : static_cast<uint32_t>((cfg >> 0) & 0x7u));
	const uint32_t txEgFC = rdmaDefaults ? 0x7u : (useDefaults ? 0x4u : static_cast<uint32_t>((cfg >> 3) & 0x7u));
	const uint32_t txInSB = rdmaDefaults ? 0x0u : (useDefaults ? 0x0u : static_cast<uint32_t>((cfg >> 6) & 0x7u));
	const uint32_t txEgSB = rdmaDefaults ? 0x0u : (useDefaults ? 0x4u : static_cast<uint32_t>((cfg >> 9) & 0x7u));
	const uint32_t rxInFC = rdmaDefaults ? 0x7u : (useDefaults ? 0x1u : static_cast<uint32_t>((cfg >> 12) & 0x7u));
	const uint32_t rxEgFC = rdmaDefaults ? 0x3u : (useDefaults ? 0x0u : static_cast<uint32_t>((cfg >> 15) & 0x7u));
	const uint32_t rxInSB = rdmaDefaults ? 0x0u : (useDefaults ? 0x1u : static_cast<uint32_t>((cfg >> 18) & 0x7u));
	const uint32_t rxEgSB = rdmaDefaults ? 0x0u : (useDefaults ? 0x0u : static_cast<uint32_t>((cfg >> 21) & 0x7u));
	const uint32_t initCr = rdmaDefaults ? 30u : (useDefaults ? 16u : static_cast<uint32_t>((cfg >> 24) & 0xFFu));
	const uint32_t crOpts = rdmaDefaults ? 0x0u : (useDefaults ? 0x4u : static_cast<uint32_t>((cfg >> 32) & 0xFu));
	const uint32_t pType = rdmaDefaults ? 8u : (useDefaults ? 6u : (static_cast<uint32_t>((cfg >> 36) & 0xFu) ? static_cast<uint32_t>((cfg >> 36) & 0xFu) : 6u));
	const uint32_t nfcCr = useDefaults ? 0u : static_cast<uint32_t>((cfg >> 40) & 0xFFu);
	const uint32_t prio = directMode ? 4u : 3u;
	const uint32_t endCr = (directMode && crOpts == 0u && initCr > 2u) ? (initCr - 2u) : 0u;

	IOThunderboltPort *nhiPort = ctrl->getNHIPort();
	IOThunderboltSwitch *rootSw = ctrl->getRootSwitch();
	IOThunderboltPort *cablePort = rootSw ? rootSw->portAtIndex(portNum, false) : nullptr;
	if (!nhiPort || !cablePort) {
		ctrl->release();
		return kIOReturnNoDevice;
	}

	IOThunderboltPath *txp = doTx ? IOThunderboltPath::withController(ctrl) : nullptr;
	IOThunderboltPath *rxp = doRx ? IOThunderboltPath::withController(ctrl) : nullptr;
	if ((doTx && !txp) || (doRx && !rxp)) {
		OSSafeReleaseNULL(txp);
		OSSafeReleaseNULL(rxp);
		ctrl->release();
		return kIOReturnNoMemory;
	}

	MeshTBCompletion txAct = {target, &MeshUKProbeUserClient::sOnPathActivate, nullptr};
	MeshTBCompletion rxAct = {target, &MeshUKProbeUserClient::sOnPathActivate, reinterpret_cast<void *>(1)};
	MeshTBCompletion txDeact = {target, &MeshUKProbeUserClient::sOnPathDeactivate, nullptr};
	MeshTBCompletion rxDeact = {target, &MeshUKProbeUserClient::sOnPathDeactivate, reinterpret_cast<void *>(1)};

	if (txp) {
		txp->setPathType(pType);
		if (crOpts != 0u) txp->setCreditOptions(crOpts);
		txp->setInitialCredits(initCr);
		if (directMode) {
			txp->setRoutingOptions(7u);
			txp->setCounterEnable(7u);
			txp->setDropPacketEnable(0u);
			if (endCr > 0u) txp->setSourceInitialCredits(endCr);
		}
		if (nfcCr > 0) txp->setNonFlowControlledCredits(nfcCr);
		txp->setSourcePort(nhiPort);
		txp->setSourceHopIDRange({txHop, txHop});
		txp->setDestinationPort(cablePort);
		txp->setDestinationHopIDRange({wireTxHop, wireTxHop});
		txp->setIngressFlowControlEnable(txInFC);
		txp->setEgressFlowControlEnable(txEgFC);
		txp->setIngressSharedBufferingEnable(txInSB);
		txp->setEgressSharedBufferingEnable(txEgSB);
		txp->setPriority(prio);
		txp->setWeight(1u);
		txp->setActivationCompletion(txAct);
		txp->setDeactivationCompletion(txDeact);
	}
	if (rxp) {
		rxp->setPathType(pType);
		if (crOpts != 0u) rxp->setCreditOptions(crOpts);
		rxp->setInitialCredits(initCr);
		if (directMode) {
			rxp->setRoutingOptions(1u);
			rxp->setCounterEnable(7u);
			rxp->setDropPacketEnable(0u);
			if (endCr > 0u) rxp->setDestinationInitialCredits(endCr);
		}
		if (nfcCr > 0) rxp->setNonFlowControlledCredits(nfcCr);
		rxp->setSourcePort(cablePort);
		rxp->setSourceHopIDRange({wireRxHop, wireRxHop});
		rxp->setDestinationPort(nhiPort);
		rxp->setDestinationHopIDRange({rxHop, rxHop});
		rxp->setIngressFlowControlEnable(rxInFC);
		rxp->setEgressFlowControlEnable(rxEgFC);
		rxp->setIngressSharedBufferingEnable(rxInSB);
		rxp->setEgressSharedBufferingEnable(rxEgSB);
		rxp->setPriority(prio);
		rxp->setWeight(1u);
		rxp->setActivationCompletion(rxAct);
		rxp->setDeactivationCompletion(rxDeact);
	}

	if (txp) {
		IOReturn kr = txp->allocate();
		if (kr != kIOReturnSuccess) {
			txp->release();
			OSSafeReleaseNULL(rxp);
			ctrl->release();
			return kr;
		}
	}
	if (rxp) {
		IOReturn kr = rxp->allocate();
		if (kr != kIOReturnSuccess) {
			if (txp) {
				txp->deallocate();
				txp->release();
			}
			rxp->release();
			ctrl->release();
			return kr;
		}
	}

	IOLockLock(target->fSessionLock);
	if (txp) {
		target->fTxPathActDone = 0;
		target->fTxPathCancel = 0;
		target->fTxActInflight = 1;
		target->fTxPathStatus = kIOReturnNotReady;
	}
	if (rxp) {
		target->fRxPathActDone = 0;
		target->fRxPathCancel = 0;
		target->fRxActInflight = 1;
		target->fRxPathStatus = kIOReturnNotReady;
	}
	IOLockUnlock(target->fSessionLock);

	if (txp) {
		target->retain();
		IOReturn kr = txp->activate();
		if (kr != kIOReturnSuccess) {
			IOLockLock(target->fSessionLock);
			target->fTxActInflight = 0;
			target->fTxPathActDone = 1;
			if (rxp) {
				target->fRxActInflight = 0;
				target->fRxPathActDone = 1;
			}
			IOLockUnlock(target->fSessionLock);
			target->release();
			txp->deallocate();
			txp->release();
			if (rxp) {
				rxp->deallocate();
				rxp->release();
			}
			ctrl->release();
			return kr;
		}
	}
	if (rxp) {
		target->retain();
		IOReturn kr = rxp->activate();
		if (kr != kIOReturnSuccess) {
			IOLockLock(target->fSessionLock);
			target->fRxActInflight = 0;
			target->fRxPathActDone = 1;
			IOLockUnlock(target->fSessionLock);
			target->release();
			if (txp) {
				uint32_t aWait = 0;
				while (target->fTxPathActDone == 0 && aWait < 50u) {
					IOSleep(10);
					aWait++;
				}
				bool handedOff = false;
				IOReturn txStSync = kIOReturnNotReady;
				IOLockLock(target->fSessionLock);
				if (target->fTxPathActDone == 0) {
					target->fTxPathCancel = 1;
					handedOff = true;
				} else {
					txStSync = target->fTxPathStatus;
				}
				IOLockUnlock(target->fSessionLock);
				if (!handedOff) {
					if (txStSync == kIOReturnSuccess) {
						target->fTxPathDeactDone = 0;
						target->retain();
						if (txp->deactivate(false) != kIOReturnSuccess) {
							txp->setDeactivationCompletion({nullptr, nullptr, nullptr});
							txp->deallocate();
							txp->release();
							target->release();
							target->fTxPathDeactDone = 1;
						} else {
							uint32_t dWait = 0;
							while (target->fTxPathDeactDone == 0 && dWait < 50u) {
								IOSleep(10);
								dWait++;
							}
						}
					} else {
						txp->setDeactivationCompletion({nullptr, nullptr, nullptr});
						txp->deallocate();
						txp->release();
					}
				}
			}
			rxp->deallocate();
			rxp->release();
			ctrl->release();
			return kr;
		}
	}

	uint32_t waitIter = 0;
	while (((txp && target->fTxPathActDone == 0) || (rxp && target->fRxPathActDone == 0)) && waitIter < 50u) {
		IOSleep(10);
		waitIter++;
	}

	const uint16_t allocTxDst = txp ? txp->getAllocatedDestinationHopID() : 0u;
	const uint16_t allocRxSrc = rxp ? rxp->getAllocatedSourceHopID() : 0u;
	const uint32_t txCr = txp ? txp->getInitialCreditsForPathTableIndex(0) : 0u;
	const uint32_t rxCr = rxp ? rxp->getInitialCreditsForPathTableIndex(0) : 0u;

	bool quiesced = false;
	bool txHandedOff = false;
	bool rxHandedOff = false;
	IOReturn txSt = kIOReturnSuccess;
	IOReturn rxSt = kIOReturnSuccess;
	IOLockLock(target->fSessionLock);
	quiesced = target->fQuiesced;
	if (txp) txSt = target->fTxPathStatus;
	if (rxp) rxSt = target->fRxPathStatus;
	if (!quiesced && txSt == kIOReturnSuccess && rxSt == kIOReturnSuccess) {
		if (txp) target->fTxPath = txp;
		if (rxp) target->fRxPath = rxp;
	} else {
		if (txp && target->fTxPathActDone == 0) {
			target->fTxPathCancel = 1;
			txHandedOff = true;
		}
		if (rxp && target->fRxPathActDone == 0) {
			target->fRxPathCancel = 1;
			rxHandedOff = true;
		}
	}
	IOLockUnlock(target->fSessionLock);

	ctrl->release();

	if (quiesced || txSt != kIOReturnSuccess || rxSt != kIOReturnSuccess) {
		if (txp && !txHandedOff) {
			if (txSt == kIOReturnSuccess) {
				target->fTxPathDeactDone = 0;
				target->retain();
				if (txp->deactivate(false) != kIOReturnSuccess) {
					txp->setDeactivationCompletion({nullptr, nullptr, nullptr});
					txp->deallocate();
					txp->release();
					target->release();
					target->fTxPathDeactDone = 1;
				} else {
					uint32_t dWait = 0;
					while (target->fTxPathDeactDone == 0 && dWait < 50u) {
						IOSleep(10);
						dWait++;
					}
				}
			} else {
				txp->setDeactivationCompletion({nullptr, nullptr, nullptr});
				txp->deallocate();
				txp->release();
			}
		}
		if (rxp && !rxHandedOff) {
			if (rxSt == kIOReturnSuccess) {
				target->fRxPathDeactDone = 0;
				target->retain();
				if (rxp->deactivate(false) != kIOReturnSuccess) {
					rxp->setDeactivationCompletion({nullptr, nullptr, nullptr});
					rxp->deallocate();
					rxp->release();
					target->release();
					target->fRxPathDeactDone = 1;
				} else {
					uint32_t dWait = 0;
					while (target->fRxPathDeactDone == 0 && dWait < 50u) {
						IOSleep(10);
						dWait++;
					}
				}
			} else {
				rxp->setDeactivationCompletion({nullptr, nullptr, nullptr});
				rxp->deallocate();
				rxp->release();
			}
		}
		args->scalarOutput[0] = (static_cast<uint64_t>(allocTxDst) << 16) | allocRxSrc;
		args->scalarOutput[1] = (static_cast<uint64_t>(txCr) << 16) | (rxCr & 0xFFFFu);
		args->scalarOutput[2] = static_cast<uint32_t>(txSt);
		args->scalarOutput[3] = static_cast<uint32_t>(rxSt);
		return quiesced ? kIOReturnAborted : ((txSt != kIOReturnSuccess) ? txSt : rxSt);
	}

	args->scalarOutput[0] = (static_cast<uint64_t>(allocTxDst) << 16) | allocRxSrc;
	args->scalarOutput[1] = (static_cast<uint64_t>(txCr) << 16) | (rxCr & 0xFFFFu);
	args->scalarOutput[2] = static_cast<uint32_t>(txSt);
	args->scalarOutput[3] = static_cast<uint32_t>(rxSt);
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sWirePrep(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	if (!target || !target->fTask || !args) {
		return kIOReturnBadArgument;
	}
	const uint64_t txVA = args->scalarInput[0];
	const uint64_t rxVA = args->scalarInput[1];
	const uint64_t bufBytes = args->scalarInput[2];
	if (txVA == 0 || rxVA == 0 || bufBytes < (MESH_UK_WIRE_POOL * 4096ULL) || bufBytes > MESH_UK_MAX_PIN_BYTES ||
	    (txVA & 0x3FFFULL) != 0 || (rxVA & 0x3FFFULL) != 0 || (bufBytes & 0x3FFFULL) != 0) {
		return kIOReturnBadArgument;
	}
	target->releaseWireCmdsLockedSafe();

	IOThunderboltController *ctrl = nullptr;
	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltReceiveQueue *rxq = nullptr;
	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fRingCtrl && target->fTxQueue && target->fRxQueue) {
		ctrl = target->fRingCtrl;
		txq = target->fTxQueue;
		rxq = target->fRxQueue;
		ctrl->retain();
		txq->retain();
		rxq->retain();
	}
	IOLockUnlock(target->fSessionLock);
	if (!ctrl || !txq || !rxq) {
		OSSafeReleaseNULL(ctrl);
		OSSafeReleaseNULL(txq);
		OSSafeReleaseNULL(rxq);
		return kIOReturnNotReady;
	}

	IOMemoryDescriptor *txMD = IOMemoryDescriptor::withAddressRange(
	    static_cast<mach_vm_address_t>(txVA), static_cast<mach_vm_size_t>(bufBytes),
	    kIODirectionOut, target->fTask);
	IOMemoryDescriptor *rxMD = IOMemoryDescriptor::withAddressRange(
	    static_cast<mach_vm_address_t>(rxVA), static_cast<mach_vm_size_t>(bufBytes),
	    kIODirectionIn, target->fTask);
	if (!txMD || !rxMD) {
		OSSafeReleaseNULL(txMD);
		OSSafeReleaseNULL(rxMD);
		txq->release();
		rxq->release();
		ctrl->release();
		return kIOReturnNoMemory;
	}
	IOReturn kr = txMD->prepare(kIODirectionOut);
	if (kr != kIOReturnSuccess) {
		txMD->release();
		rxMD->release();
		txq->release();
		rxq->release();
		ctrl->release();
		return kr;
	}
	kr = rxMD->prepare(kIODirectionIn);
	if (kr != kIOReturnSuccess) {
		txMD->complete(kIODirectionOut);
		txMD->release();
		rxMD->release();
		txq->release();
		rxq->release();
		ctrl->release();
		return kr;
	}

	IOThunderboltTransmitCommand *txCmds[MESH_UK_WIRE_POOL] = {nullptr};
	IOThunderboltReceiveCommand *rxCmds[MESH_UK_WIRE_POOL] = {nullptr};
	bool allocOk = true;
	for (uint32_t i = 0; i < MESH_UK_WIRE_POOL; i++) {
		txCmds[i] = IOThunderboltTransmitCommand::withControllerAndQueue(ctrl, txq);
		rxCmds[i] = IOThunderboltReceiveCommand::withControllerAndQueue(ctrl, rxq);
		if (!txCmds[i] || !rxCmds[i]) {
			allocOk = false;
			break;
		}
		MeshTBCompletion txComp = {target, &MeshUKProbeUserClient::sOnTxCmdComplete, reinterpret_cast<void *>(static_cast<uintptr_t>(i))};
		MeshTBCompletion rxComp = {target, &MeshUKProbeUserClient::sOnRxCmdComplete, reinterpret_cast<void *>(static_cast<uintptr_t>(i))};
		txCmds[i]->setMemoryDescriptor(txMD);
		txCmds[i]->setCompletion(txComp);
		rxCmds[i]->setMemoryDescriptor(rxMD);
		rxCmds[i]->setCompletion(rxComp);
	}
	txq->release();
	rxq->release();
	ctrl->release();

	if (!allocOk) {
		for (uint32_t i = 0; i < MESH_UK_WIRE_POOL; i++) {
			if (txCmds[i]) { txCmds[i]->setMemoryDescriptor(nullptr); txCmds[i]->release(); }
			if (rxCmds[i]) { rxCmds[i]->setMemoryDescriptor(nullptr); rxCmds[i]->release(); }
		}
		txMD->complete(kIODirectionOut);
		txMD->release();
		rxMD->complete(kIODirectionIn);
		rxMD->release();
		return kIOReturnNoMemory;
	}

	bool quiesced = false;
	IOLockLock(target->fSessionLock);
	quiesced = target->fQuiesced;
	if (!quiesced) {
		target->fWireTxMD = txMD;
		target->fWireRxMD = rxMD;
		target->fWireBufBytes = bufBytes;
		for (uint32_t i = 0; i < MESH_UK_WIRE_POOL; i++) {
			target->fWireTxCmds[i] = txCmds[i];
			target->fWireRxCmds[i] = rxCmds[i];
			target->fWireRxSignalVals[i] = 0;
		}
		target->fWireTxDone = 0;
		target->fWireRxDone = 0;
		target->fWireLastRxBytes = 0;
		target->fWireLastRxStatus = kIOReturnSuccess;
	}
	IOLockUnlock(target->fSessionLock);

	if (quiesced) {
		for (uint32_t i = 0; i < MESH_UK_WIRE_POOL; i++) {
			txCmds[i]->setMemoryDescriptor(nullptr);
			txCmds[i]->release();
			rxCmds[i]->setMemoryDescriptor(nullptr);
			rxCmds[i]->release();
		}
		txMD->complete(kIODirectionOut);
		txMD->release();
		rxMD->complete(kIODirectionIn);
		rxMD->release();
		return kIOReturnAborted;
	}

	args->scalarOutput[0] = MESH_UK_WIRE_POOL;
	args->scalarOutput[1] = bufBytes;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sWirePostRx(MeshUKProbeUserClient *target, void *ref,
                                            IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const uint32_t slot = static_cast<uint32_t>(args->scalarInput[0]);
	const uint64_t rxOff = args->scalarInput[1];
	const uint64_t rxLen = args->scalarInput[2];
	const uint64_t sigVal = args->scalarInput[3];
	if (slot >= MESH_UK_WIRE_POOL) {
		return kIOReturnBadArgument;
	}

	IOThunderboltReceiveQueue *rxq = nullptr;
	IOThunderboltReceiveCommand *rxCmd = nullptr;
	uint64_t maxBytes = 0;
	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fRxQueue && target->fWireRxCmds[slot]) {
		rxq = target->fRxQueue;
		rxCmd = target->fWireRxCmds[slot];
		maxBytes = target->fWireBufBytes;
		target->fWireRxSignalVals[slot] = sigVal;
		rxq->retain();
		rxCmd->retain();
	}
	IOLockUnlock(target->fSessionLock);
	if (!rxq || !rxCmd) {
		return kIOReturnNotReady;
	}
	if (rxLen == 0 || rxOff + rxLen > maxBytes || (rxLen & 3ULL) != 0ULL) {
		rxCmd->release();
		rxq->release();
		return kIOReturnBadArgument;
	}

	rxCmd->setOffset(rxOff);
	rxCmd->setLength(rxLen);
	IOReturn kr = rxq->submit(rxCmd);
	rxCmd->release();
	rxq->release();

	args->scalarOutput[0] = (kr == kIOReturnSuccess) ? 1ULL : 0ULL;
	args->scalarOutput[1] = target->fWireRxDone;
	args->scalarOutput[2] = target->fWireLastRxBytes;
	args->scalarOutput[3] = static_cast<uint32_t>(target->fWireLastRxStatus);
	return kr;
}

IOReturn MeshUKProbeUserClient::sWireSendTx(MeshUKProbeUserClient *target, void *ref,
                                            IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const uint32_t slot = static_cast<uint32_t>(args->scalarInput[0]);
	const uint64_t txOffOrEvVal = args->scalarInput[1];
	const uint64_t txLen = args->scalarInput[2];
	const uint64_t mode = args->scalarInput[3];
	if (slot >= MESH_UK_WIRE_POOL) {
		return kIOReturnBadArgument;
	}

	if (mode == 2ULL) {
		// GPU MTLSharedEvent doorbell -> EL1 NHI TX submit (ZERO userspace syscall on hot path!).
		IOSurfaceSharedEvent *txEv = nullptr;
		IOSurfaceSharedEventListener *listener = nullptr;
		uint64_t maxBytes = 0;
		IOLockLock(target->fSessionLock);
		if (!target->fQuiesced && target->fTxEvent && target->fEvListener && target->fTxQueue && target->fWireTxCmds[slot]) {
			txEv = target->fTxEvent;
			listener = target->fEvListener;
			maxBytes = target->fWireBufBytes;
			txEv->retain();
			listener->retain();
		}
		IOLockUnlock(target->fSessionLock);
		if (!txEv || !listener) {
			return kIOReturnNotReady;
		}
		if (txLen == 0 || static_cast<uint64_t>(slot) * 4096ULL + txLen > maxBytes || (txLen & 3ULL) != 0ULL) {
			txEv->release();
			listener->release();
			return kIOReturnBadArgument;
		}
		const uint64_t packed = (static_cast<uint64_t>(slot) << 32) | (txLen & 0xFFFFFFFFULL);
		IOReturn kr = txEv->notifyListener(listener, txOffOrEvVal, packed, target,
		                                   &MeshUKProbeUserClient::sOnGpuDoorbellTx);
		txEv->release();
		listener->release();
		args->scalarOutput[0] = target->fWireTxDone;
		args->scalarOutput[1] = target->fWireRxDone;
		args->scalarOutput[2] = target->fWireLastRxBytes;
		args->scalarOutput[3] = static_cast<uint32_t>(target->fWireLastRxStatus);
		return kr;
	}

	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltTransmitCommand *txCmd = nullptr;
	uint64_t maxBytes = 0;
	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fTxQueue && target->fWireTxCmds[slot]) {
		txq = target->fTxQueue;
		txCmd = target->fWireTxCmds[slot];
		maxBytes = target->fWireBufBytes;
		txq->retain();
		txCmd->retain();
	}
	IOLockUnlock(target->fSessionLock);
	if (!txq || !txCmd) {
		return kIOReturnNotReady;
	}
	if (txLen == 0 || txOffOrEvVal + txLen > maxBytes || (txLen & 3ULL) != 0ULL) {
		txCmd->release();
		txq->release();
		return kIOReturnBadArgument;
	}

	const uint64_t prevTx = target->fWireTxDone;
	txCmd->setOffset(txOffOrEvVal);
	txCmd->setLength(txLen);
	txCmd->setSOF(1);
	txCmd->setEOF(2);
	IOReturn kr = txq->submit(txCmd);
	txCmd->release();
	txq->release();

	if (kr == kIOReturnSuccess && mode == 1ULL) {
		uint32_t spin = 0;
		while (target->fWireTxDone == prevTx && spin < 50000u) {
			spin++;
		}
		uint32_t slp = 0;
		while (target->fWireTxDone == prevTx && slp < 50u) {
			IOSleep(1);
			slp++;
		}
	}

	args->scalarOutput[0] = target->fWireTxDone;
	args->scalarOutput[1] = target->fWireRxDone;
	args->scalarOutput[2] = target->fWireLastRxBytes;
	args->scalarOutput[3] = static_cast<uint32_t>(target->fWireLastRxStatus);
	return kr;
}

IOReturn MeshUKProbeUserClient::sWirePoll(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	args->scalarOutput[0] = target->fWireTxDone;
	args->scalarOutput[1] = target->fWireRxDone;
	args->scalarOutput[2] = target->fWireLastRxBytes;
	args->scalarOutput[3] = static_cast<uint32_t>(target->fWireLastRxStatus);
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sRingStart(MeshUKProbeUserClient *target, void *ref,
                                           IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltReceiveQueue *rxq = nullptr;
	bool directMode = false;
	bool alreadyStarted = false;
	uint64_t exTxDesc = 0, exRxDesc = 0, exTxDev = 0, exRxDev = 0;

	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fTxQueue && target->fRxQueue) {
		directMode = target->fDirectMode;
		alreadyStarted = target->fRingsStarted;
		if (alreadyStarted) {
			if (target->fTxDescMem) exTxDesc = target->fTxDescMem->getLength();
			if (target->fRxDescMem) exRxDesc = target->fRxDescMem->getLength();
			if (target->fTxDevMem) exTxDev = target->fTxDevMem->getLength();
			if (target->fRxDevMem) exRxDev = target->fRxDevMem->getLength();
		} else {
			txq = target->fTxQueue;
			rxq = target->fRxQueue;
			txq->retain();
			rxq->retain();
		}
	}
	IOLockUnlock(target->fSessionLock);

	if (alreadyStarted) {
		args->scalarOutput[0] = exTxDesc;
		args->scalarOutput[1] = exRxDesc;
		args->scalarOutput[2] = exTxDev;
		args->scalarOutput[3] = exRxDev;
		return kIOReturnSuccess;
	}
	if (!txq || !rxq) {
		return kIOReturnNotReady;
	}

	IOReturn kr = txq->start();
	if (kr != kIOReturnSuccess) {
		txq->release();
		rxq->release();
		return kr;
	}
	kr = rxq->start();
	if (kr != kIOReturnSuccess) {
		txq->stop();
		txq->closeGate();
		txq->completeAllCommands(kIOReturnAborted);
		txq->openGate();
		txq->release();
		rxq->release();
		return kr;
	}

	IOMemoryDescriptor *txDesc = txq->copyDescriptorMemory();
	IOMemoryDescriptor *rxDesc = rxq->copyDescriptorMemory();
	IOMemoryDescriptor *txDev = directMode ? txq->copyDeviceMemory() : nullptr;
	IOMemoryDescriptor *rxDev = directMode ? rxq->copyDeviceMemory() : nullptr;

	if (directMode && (!txDesc || !rxDesc || !txDev || !rxDev)) {
		OSSafeReleaseNULL(txDesc);
		OSSafeReleaseNULL(rxDesc);
		OSSafeReleaseNULL(txDev);
		OSSafeReleaseNULL(rxDev);
		txq->stop();
		txq->closeGate();
		txq->completeAllCommands(kIOReturnAborted);
		txq->openGate();
		rxq->stop();
		rxq->closeGate();
		rxq->completeAllCommands(kIOReturnAborted);
		rxq->openGate();
		txq->release();
		rxq->release();
		return kIOReturnNoResources;
	}

	const uint64_t txDescBytes = txDesc ? txDesc->getLength() : 0ULL;
	const uint64_t rxDescBytes = rxDesc ? rxDesc->getLength() : 0ULL;
	const uint64_t txDevBytes = txDev ? txDev->getLength() : 0ULL;
	const uint64_t rxDevBytes = rxDev ? rxDev->getLength() : 0ULL;

	bool stored = false;
	IOLockLock(target->fSessionLock);
	if (!target->fQuiesced && target->fTxQueue == txq && target->fRxQueue == rxq && !target->fRingsStarted) {
		target->fRingsStarted = true;
		if (directMode) {
			target->fTxDescMem = txDesc;
			target->fTxDevMem = txDev;
			target->fRxDescMem = rxDesc;
			target->fRxDevMem = rxDev;
			txDesc = nullptr;
			txDev = nullptr;
			rxDesc = nullptr;
			rxDev = nullptr;
		}
		stored = true;
	}
	IOLockUnlock(target->fSessionLock);

	OSSafeReleaseNULL(txDesc);
	OSSafeReleaseNULL(txDev);
	OSSafeReleaseNULL(rxDesc);
	OSSafeReleaseNULL(rxDev);

	if (!stored) {
		txq->stop();
		txq->closeGate();
		txq->completeAllCommands(kIOReturnAborted);
		txq->openGate();
		rxq->stop();
		rxq->closeGate();
		rxq->completeAllCommands(kIOReturnAborted);
		rxq->openGate();
		txq->release();
		rxq->release();
		return kIOReturnAborted;
	}

	txq->release();
	rxq->release();

	args->scalarOutput[0] = txDescBytes;
	args->scalarOutput[1] = rxDescBytes;
	args->scalarOutput[2] = txDevBytes;
	args->scalarOutput[3] = rxDevBytes;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::pinArenaSlot(uint32_t slot, uint64_t va, uint64_t len,
                                             uint64_t *outTxIova, uint64_t *outRxIova, uint64_t *outSegs) {
	if (!fTask || !outTxIova || !outRxIova || !outSegs) {
		return kIOReturnBadArgument;
	}
	if (slot >= MESH_UK_MAX_ARENA_EXTENTS || va == 0 || len == 0 || len > MESH_UK_MAX_EXTENT_BYTES ||
	    (va & 0x3FFFULL) != 0 || (len & 0x3FFFULL) != 0 || va + len <= va) {
		return kIOReturnBadArgument;
	}
	unpinArenaSlotLockedSafe(slot);

	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltReceiveQueue *rxq = nullptr;
	IOLockLock(fSessionLock);
	if (!fQuiesced && fTxQueue && fRxQueue) {
		txq = fTxQueue;
		rxq = fRxQueue;
		txq->retain();
		rxq->retain();
	}
	IOLockUnlock(fSessionLock);
	if (!txq || !rxq) {
		return kIOReturnNotReady;
	}

	IOMapper *txMap = txq->copyMapper();
	IOMapper *rxMap = rxq->copyMapper();
	if (!txMap || !rxMap) {
		OSSafeReleaseNULL(txMap);
		OSSafeReleaseNULL(rxMap);
		txq->release();
		rxq->release();
		return kIOReturnNoDevice;
	}
	const char *txCN = txMap->getMetaClass() ? txMap->getMetaClass()->getClassName() : "";
	const char *rxCN = rxMap->getMetaClass() ? rxMap->getMetaClass()->getClassName() : "";
	if (strcmp(txCN, "IOThunderboltMultiMapper") == 0 || strcmp(rxCN, "IOThunderboltMultiMapper") == 0) {
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kIOReturnUnsupported;
	}

	IOMemoryDescriptor *txMD = IOMemoryDescriptor::withAddressRange(
	    static_cast<mach_vm_address_t>(va), static_cast<mach_vm_size_t>(len),
	    kIODirectionInOut, fTask);
	IOMemoryDescriptor *rxMD = IOMemoryDescriptor::withAddressRange(
	    static_cast<mach_vm_address_t>(va), static_cast<mach_vm_size_t>(len),
	    kIODirectionInOut, fTask);
	if (!txMD || !rxMD) {
		OSSafeReleaseNULL(txMD);
		OSSafeReleaseNULL(rxMD);
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kIOReturnNoMemory;
	}
	IOReturn kr = txMD->prepare(kIODirectionInOut);
	if (kr != kIOReturnSuccess) {
		txMD->release();
		rxMD->release();
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kr;
	}
	kr = rxMD->prepare(kIODirectionInOut);
	if (kr != kIOReturnSuccess) {
		txMD->complete(kIODirectionInOut);
		txMD->release();
		rxMD->release();
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kr;
	}

	const uint64_t txPg = txMap->getPageSize();
	const uint64_t rxPg = rxMap->getPageSize();
	const UInt32 txAlign = (txPg >= 4096ULL && txPg <= 65536ULL) ? static_cast<UInt32>(txPg) : 16384u;
	const UInt32 rxAlign = (rxPg >= 4096ULL && rxPg <= 65536ULL) ? static_cast<UInt32>(rxPg) : 16384u;

	IODMACommand *txDma = IODMACommand::withSpecification(
	    IODMACommand::OutputHost64, 64, 0, IODMACommand::kMapped, 0, txAlign, txMap, nullptr);
	IODMACommand *rxDma = IODMACommand::withSpecification(
	    IODMACommand::OutputHost64, 64, 0, IODMACommand::kMapped, 0, rxAlign, rxMap, nullptr);
	if (!txDma || !rxDma) {
		OSSafeReleaseNULL(txDma);
		OSSafeReleaseNULL(rxDma);
		txMD->complete(kIODirectionInOut);
		txMD->release();
		rxMD->complete(kIODirectionInOut);
		rxMD->release();
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kIOReturnNoMemory;
	}
	kr = txDma->setMemoryDescriptor(txMD, true);
	if (kr != kIOReturnSuccess) {
		txDma->release();
		rxDma->release();
		txMD->complete(kIODirectionInOut);
		txMD->release();
		rxMD->complete(kIODirectionInOut);
		rxMD->release();
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kr;
	}
	kr = rxDma->setMemoryDescriptor(rxMD, true);
	if (kr != kIOReturnSuccess) {
		txDma->clearMemoryDescriptor();
		txDma->release();
		rxDma->release();
		txMD->complete(kIODirectionInOut);
		txMD->release();
		rxMD->complete(kIODirectionInOut);
		rxMD->release();
		txMap->release();
		rxMap->release();
		txq->release();
		rxq->release();
		return kr;
	}

	uint64_t txIovaBase = 0, txMapped = 0;
	uint32_t txSegs = 0, iter = 0;
	UInt64 offset = 0;
	while (offset < len && iter < MESH_UK_MAX_ITER) {
		IODMACommand::Segment64 seg = {0, 0};
		UInt32 numSeg = 1;
		kr = txDma->gen64IOVMSegments(&offset, &seg, &numSeg);
		if (kr != kIOReturnSuccess || numSeg == 0) {
			break;
		}
		if (txSegs == 0) txIovaBase = seg.fIOVMAddr;
		txMapped += seg.fLength;
		txSegs++;
		iter++;
	}

	uint64_t rxIovaBase = 0, rxMapped = 0;
	uint32_t rxSegs = 0;
	iter = 0;
	offset = 0;
	while (offset < len && iter < MESH_UK_MAX_ITER) {
		IODMACommand::Segment64 seg = {0, 0};
		UInt32 numSeg = 1;
		kr = rxDma->gen64IOVMSegments(&offset, &seg, &numSeg);
		if (kr != kIOReturnSuccess || numSeg == 0) {
			break;
		}
		if (rxSegs == 0) rxIovaBase = seg.fIOVMAddr;
		rxMapped += seg.fLength;
		rxSegs++;
		iter++;
	}

	MeshUKArenaExtent ext = {txMD, rxMD, txDma, rxDma, txMap, rxMap, len};

	// Enforce single contiguous DART IOVA window per extent so EL0 arithmetic (iova[off >> shift] + (off & mask)) is exact.
	if (txSegs != 1u || rxSegs != 1u || txMapped != len || rxMapped != len) {
		destroyArenaExtent(ext);
		txq->release();
		rxq->release();
		return kIOReturnNotAligned;
	}

	bool stored = false;
	IOLockLock(fSessionLock);
	if (!fQuiesced && fTxQueue == txq && fRxQueue == rxq && fArenaExtents[slot].txMD == nullptr) {
		fArenaExtents[slot] = ext;
		fArenaTotalBytes += len;
		OSAddAtomic64(static_cast<SInt64>(len), &gMeshUKGlobalPinnedBytes);
		stored = true;
	}
	IOLockUnlock(fSessionLock);

	txq->release();
	rxq->release();

	if (!stored) {
		destroyArenaExtent(ext);
		return kIOReturnAborted;
	}

	*outTxIova = txIovaBase;
	*outRxIova = rxIovaBase;
	*outSegs = (static_cast<uint64_t>(txSegs) << 32) | static_cast<uint64_t>(rxSegs);
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sArenaPin(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const uint64_t va = args->scalarInput[0];
	const uint64_t len = args->scalarInput[1];
	target->unpinArenaLockedSafe();
	uint64_t txIova = 0, rxIova = 0, segs = 0;
	IOReturn kr = target->pinArenaSlot(0u, va, len, &txIova, &rxIova, &segs);
	if (kr != kIOReturnSuccess) {
		return kr;
	}
	args->scalarOutput[0] = txIova;
	args->scalarOutput[1] = rxIova;
	args->scalarOutput[2] = segs;
	args->scalarOutput[3] = len;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sArenaPinExtent(MeshUKProbeUserClient *target, void *ref,
                                                IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const uint64_t rawSlot = args->scalarInput[0];
	const uint64_t va = args->scalarInput[1];
	const uint64_t len = args->scalarInput[2];
	if (rawSlot >= MESH_UK_MAX_ARENA_EXTENTS) {
		return kIOReturnBadArgument;
	}
	uint64_t txIova = 0, rxIova = 0, segs = 0;
	IOReturn kr = target->pinArenaSlot(static_cast<uint32_t>(rawSlot), va, len, &txIova, &rxIova, &segs);
	if (kr != kIOReturnSuccess) {
		return kr;
	}
	args->scalarOutput[0] = txIova;
	args->scalarOutput[1] = rxIova;
	args->scalarOutput[2] = segs;
	args->scalarOutput[3] = len;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sCaps(MeshUKProbeUserClient *target, void *ref,
                                      IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	args->scalarOutput[0] = MESH_UK_VER_PACKED;
	args->scalarOutput[1] = MESH_UK_MAX_ARENA_EXTENTS;
	args->scalarOutput[2] = MESH_UK_MAX_EXTENT_BYTES;
	args->scalarOutput[3] = MESH_UK_FEATURES;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sArenaUnpin(MeshUKProbeUserClient *target, void *ref,
                                            IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	target->unpinArenaLockedSafe();
	args->scalarOutput[0] = 1ULL;
	return kIOReturnSuccess;
}

extern "C" {
#include <mach/mach_types.h>

extern kern_return_t _start(kmod_info_t *ki, void *data);
extern kern_return_t _stop(kmod_info_t *ki, void *data);

__attribute__((visibility("default")))
KMOD_EXPLICIT_DECL(io.mesh.MeshUKProbe, "0.7.0", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
}
