#include <IOKit/IODMACommand.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMapper.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOService.h>
#include <IOKit/IOSubMemoryDescriptor.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOWorkLoop.h>
#include <kern/task_ref.h>
#include <libkern/OSAtomic.h>
#include <libkern/c++/OSIterator.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <mach/mach_time.h>

#define MESH_UK_LOG(fmt, ...) IOLog("MeshUKProbe: " fmt "\n", ##__VA_ARGS__)
#define MESH_UK_ALLOWED_BUILD "26B131"
#define MESH_UK_MAX_ITER 64u
#define MESH_UK_MAX_PIN_BYTES (256ULL * 1024ULL * 1024ULL)
#define MESH_UK_MAX_ARENA_EXTENTS 2048u
#define MESH_UK_MAX_EXTENT_BYTES (256ULL << 30)
#define MESH_UK_VER_PACKED ((0ULL << 32) | (8ULL << 16) | 0ULL)
#define MESH_UK_FEATURES 0x1FFULL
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
	kMeshUKSelPinExtentDir = 19,
	kMeshUKSelUnpinSlot = 20,
	kMeshUKSelVolumePin = 21,
	kMeshUKSelVolumeAttach = 22,
	kMeshUKSelVolumeUnpin = 23,
	kMeshUKSelCount = 24,
};

class MeshUKProbeUserClient;

class MeshUKDirectMap : public IOSubMemoryDescriptor {
	OSDeclareDefaultStructors(MeshUKDirectMap)
public:
	bool initWithBacking(IOMemoryDescriptor *md);
	IOMemoryMap *takeMapping();
	IOMemoryMap *makeMapping(IOMemoryDescriptor *owner, task_t task, IOVirtualAddress address,
	                         IOOptionBits options, IOByteCount offset, IOByteCount length) APPLE_KEXT_OVERRIDE;
	void free() APPLE_KEXT_OVERRIDE;

private:
	// The backing descriptor owns every map. Supply the unused slots locally because
	// the SDK and running kernels can mangle their VM map parameter differently.
	IOReturn doMap(vm_map_t, IOVirtualAddress *, IOOptionBits, IOByteCount, IOByteCount) APPLE_KEXT_OVERRIDE {
		return kIOReturnUnsupported;
	}
	IOReturn doUnmap(vm_map_t, IOVirtualAddress, IOByteCount) APPLE_KEXT_OVERRIDE {
		return kIOReturnUnsupported;
	}
	IOLock *fLock {nullptr};
	IOMemoryMap *fMapping {nullptr};
	bool fMappingInFlight {false};
	bool fRevoked {false};
};

struct MeshUKVolumeUser {
	MeshUKProbeUserClient *client;
	MeshUKVolumeUser *next;
	MeshUKVolumeUser **prev;
};

struct MeshUKSharedExtent {
	uint64_t handle;
	MeshUKProbeUserClient *owner;
	uint32_t ownerSlot;
	task_t sourceTask;
	IOMemoryDescriptor *md;
	uint64_t bytes;
	uint32_t refCount;
	bool retired;
	MeshUKVolumeUser *users;
	IOLock *cmdLock;
	struct Waiter { Waiter *next; };
	Waiter *firstWaiter;
	Waiter *lastWaiter;
	bool cmdBusy;

	void enterDMA();
	void leaveDMA();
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
	friend class MeshUKProbeUserClient;
	IOReturn publishVolume(MeshUKSharedExtent *extent, uint64_t &handle);
	MeshUKSharedExtent *retainVolume(uint64_t handle);
	bool retireVolumes(MeshUKProbeUserClient *owner, uint64_t handle, MeshUKVolumeUser *&pending);
	void releaseVolume(MeshUKSharedExtent *extent, MeshUKVolumeUser *user = nullptr);

	IOLock *fVolLock {nullptr};
	MeshUKSharedExtent *fVolumes[MESH_UK_MAX_ARENA_EXTENTS] {};
	uint64_t fVolumeGeneration {0};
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
	struct MeshUKArenaBinding {
		MeshUKSharedExtent *shared;
		MeshUKVolumeUser *volumeUser;
		IOMemoryDescriptor *privateMD;
		IODMACommand *txDMA, *rxDMA;
		IOMapper *txMapper, *rxMapper;
		uint64_t txIova, rxIova, bytes, privateVa;
		uint32_t dirMask;
		bool sharedMapper;
		MeshUKArenaBinding *nextRetired;
	};

	void destroyArenaBinding(MeshUKArenaBinding *binding);
	MeshUKArenaBinding *retireArenaBindingLocked(MeshUKArenaBinding *binding);
	void releaseDirectMappingsLockedSafe();
	void releaseRingsLockedSafe();
	void releaseWireCmdsLockedSafe();
	void releasePathsLockedSafe(uint32_t mask = 3u);
	void unpinArenaSlotLockedSafe(uint32_t slot);
	void unpinArenaLockedSafe();
	IOReturn pinArenaSlot(uint64_t slot, uint64_t va, uint64_t len,
	                     uint64_t dir, uint64_t handle, uint64_t *output, bool legacy = false);
	void unpinBufferLockedSafe();
	void detachEventsLockedSafe();
	void quiesceSession(MeshUKVolumeUser **pending = nullptr);
	static void quiesceVolumeUsers(MeshUKVolumeUser *pending);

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
	static IOReturn sPinExtentDir(MeshUKProbeUserClient *target, void *ref, IOExternalMethodArguments *args);
	static IOReturn sUnpinSlot(MeshUKProbeUserClient *target, void *ref, IOExternalMethodArguments *args);
	static IOReturn sVolumePin(MeshUKProbeUserClient *target, void *ref, IOExternalMethodArguments *args);
	static IOReturn sVolumeAttach(MeshUKProbeUserClient *target, void *ref, IOExternalMethodArguments *args);
	static IOReturn sVolumeUnpin(MeshUKProbeUserClient *target, void *ref, IOExternalMethodArguments *args);

	static const IOExternalMethodDispatch sMethods[kMeshUKSelCount];

	MeshUKProbe *fProvider {nullptr};
	task_t fTask {nullptr};
	IOLock *fSessionLock {nullptr};
	bool fQuiesced {false};
	bool fQuiescing {false};
	bool fQuiesceDone {false};
	bool fMethodActive {false};
	uint32_t fInflightDoorbell {0};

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
	MeshUKDirectMap *fDirectMaps[4] {};

	MeshUKArenaBinding *fArenaSlots[MESH_UK_MAX_ARENA_EXTENTS] {};
	MeshUKArenaBinding *fRetiredBindings {nullptr};
	uint64_t fRetiredCount {0};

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
OSDefineMetaClassAndStructors(MeshUKDirectMap, IOSubMemoryDescriptor)

bool MeshUKDirectMap::initWithBacking(IOMemoryDescriptor *md) {
	fLock = IOLockAlloc();
	return fLock && initSubRange(md, 0, md->getLength(), md->getDirection());
}

IOMemoryMap *MeshUKDirectMap::makeMapping(IOMemoryDescriptor *owner, task_t task, IOVirtualAddress address,
                                          IOOptionBits options, IOByteCount offset, IOByteCount length) {
	IOLockLock(fLock);
	const bool begin = !fRevoked && !fMappingInFlight && !fMapping;
	if (begin) {
		fMappingInFlight = true;
	}
	IOLockUnlock(fLock);
	if (!begin) {
		reinterpret_cast<IOMemoryMap *>(address)->release();
		return nullptr;
	}
	auto *mapping = IOSubMemoryDescriptor::makeMapping(owner, task, address, options, offset, length);
	if (mapping) {
		mapping->retain();
	}
	IOLockLock(fLock);
	fMapping = mapping;
	fMappingInFlight = false;
	IOLockWakeup(fLock, &fMappingInFlight, true);
	IOLockUnlock(fLock);
	return mapping;
}

IOMemoryMap *MeshUKDirectMap::takeMapping() {
	IOLockLock(fLock);
	fRevoked = true;
	if (fMappingInFlight) {
		IOLockSleep(fLock, &fMappingInFlight, THREAD_UNINT);
	}
	auto *mapping = fMapping;
	fMapping = nullptr;
	IOLockUnlock(fLock);
	return mapping;
}

void MeshUKDirectMap::free() {
	if (fLock) {
		IOLockFree(fLock);
	}
	IOSubMemoryDescriptor::free();
}

static volatile SInt64 gMeshUKGlobalPinnedBytes = 0;

static bool validArenaRange(uint64_t va, uint64_t bytes) {
	return va != 0 && bytes != 0 && bytes <= MESH_UK_MAX_EXTENT_BYTES &&
	       ((va | bytes) & 0x3FFFULL) == 0 && va + bytes > va;
}

static IOReturn preparePinnedMemory(task_t task, uint64_t va, uint64_t bytes, IOMemoryDescriptor *&md,
                                  IODirection direction = kIODirectionInOut) {
	md = IOMemoryDescriptor::withAddressRange(va, bytes, direction, task);
	if (!md) {
		return kIOReturnNoMemory;
	}
	const IOReturn kr = md->prepare(direction);
	if (kr == kIOReturnSuccess) {
		OSAddAtomic64(static_cast<SInt64>(bytes), &gMeshUKGlobalPinnedBytes);
	} else {
		OSSafeReleaseNULL(md);
	}
	return kr;
}

static void completePinnedMemory(IOMemoryDescriptor *md, uint64_t bytes,
                                IODirection direction = kIODirectionInOut) {
	md->complete(direction);
	OSAddAtomic64(-static_cast<SInt64>(bytes), &gMeshUKGlobalPinnedBytes);
	md->release();
}

void MeshUKSharedExtent::enterDMA() {
	Waiter waiter {};
	IOLockLock(cmdLock);
	if (cmdBusy) {
		if (lastWaiter) {
			lastWaiter->next = &waiter;
		} else {
			firstWaiter = &waiter;
		}
		lastWaiter = &waiter;
		IOLockSleep(cmdLock, &waiter, THREAD_UNINT);
	} else {
		cmdBusy = true;
	}
	IOLockUnlock(cmdLock);
}

void MeshUKSharedExtent::leaveDMA() {
	IOLockLock(cmdLock);
	if (auto *waiter = firstWaiter) {
		firstWaiter = waiter->next;
		if (!firstWaiter) {
			lastWaiter = nullptr;
		}
		IOLockWakeup(cmdLock, waiter, true);
	} else {
		cmdBusy = false;
	}
	IOLockUnlock(cmdLock);
}

IOReturn MeshUKProbe::publishVolume(MeshUKSharedExtent *extent, uint64_t &handle) {
	uint32_t slot = MESH_UK_MAX_ARENA_EXTENTS;
	bool occupied = false;
	IOLockLock(fVolLock);
	for (uint32_t i = 0; i < MESH_UK_MAX_ARENA_EXTENTS; ++i) {
		const auto *current = fVolumes[i];
		if (!current && slot == MESH_UK_MAX_ARENA_EXTENTS) {
			slot = i;
		}
		if (current && current->owner == extent->owner && current->ownerSlot == extent->ownerSlot) {
			occupied = true;
			break;
		}
	}
	if (!occupied && slot < MESH_UK_MAX_ARENA_EXTENTS && fVolumeGeneration < (UINT64_MAX >> 16)) {
		handle = (++fVolumeGeneration << 16) | slot;
		extent->handle = handle;
		fVolumes[slot] = extent;
	}
	IOLockUnlock(fVolLock);
	return handle != 0 ? kIOReturnSuccess : (occupied ? kIOReturnExclusiveAccess : kIOReturnNoResources);
}

MeshUKSharedExtent *MeshUKProbe::retainVolume(uint64_t handle) {
	const uint64_t slot = handle & 0xFFFFULL;
	if (slot >= MESH_UK_MAX_ARENA_EXTENTS) {
		return nullptr;
	}
	IOLockLock(fVolLock);
	auto *extent = fVolumes[slot];
	if (extent && extent->handle == handle && extent->refCount < 16384u) {
		++extent->refCount;
	} else {
		extent = nullptr;
	}
	IOLockUnlock(fVolLock);
	return extent;
}

void MeshUKProbe::releaseVolume(MeshUKSharedExtent *extent, MeshUKVolumeUser *user) {
	IOLockLock(fVolLock);
	if (user && !extent->retired) {
		*user->prev = user->next;
		if (user->next) {
			user->next->prev = user->prev;
		}
	} else {
		user = nullptr;
	}
	const bool last = --extent->refCount == 0;
	IOLockUnlock(fVolLock);
	if (user) {
		user->client->release();
		IOFree(user, sizeof(*user));
	}
	if (last) {
		if (extent->md) {
			completePinnedMemory(extent->md, extent->bytes);
		}
		task_deallocate(extent->sourceTask);
		if (extent->cmdLock) {
			IOLockFree(extent->cmdLock);
		}
		IOFree(extent, sizeof(*extent));
	}
}

bool MeshUKProbe::retireVolumes(MeshUKProbeUserClient *owner, uint64_t handle, MeshUKVolumeUser *&pending) {
	const uint64_t first = handle == 0 ? 0 : handle & 0xFFFFULL;
	const uint64_t limit = handle == 0 ? MESH_UK_MAX_ARENA_EXTENTS : first + 1;
	bool found = false;
	for (uint64_t i = first; i < limit && i < MESH_UK_MAX_ARENA_EXTENTS; ++i) {
		IOLockLock(fVolLock);
		auto *extent = fVolumes[i];
		if (extent && extent->owner == owner && (handle == 0 || extent->handle == handle)) {
			fVolumes[i] = nullptr;
			extent->retired = true;
			extent->owner = nullptr;
			auto *user = extent->users;
			for (uint32_t j = 0; user != nullptr && j < extent->refCount; ++j) {
				auto *next = user->next;
				user->next = pending;
				pending = user;
				user = next;
			}
			extent->users = nullptr;
		} else {
			extent = nullptr;
		}
		IOLockUnlock(fVolLock);
		if (extent) {
			found = true;
			releaseVolume(extent);
		}
	}
	return found;
}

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
	fVolLock = IOLockAlloc();
	if (!fStateLock || !fVolLock) {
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
	if (fVolLock) {
		IOLockFree(fVolLock);
	}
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
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sPinExtentDir, 4, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sUnpinSlot, 1, 0, 1, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sVolumePin, 3, 0, 2, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sVolumeAttach, 3, 0, 4, 0 },
	{ (IOExternalMethodAction)&MeshUKProbeUserClient::sVolumeUnpin, 1, 0, 1, 0 },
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
	auto *mesh = OSDynamicCast(MeshUKProbe, provider);
	if (!mesh || !IOUserClient::start(provider)) {
		return false;
	}
	mesh->retain();
	fProvider = mesh;
	fProvider->transitionState(kMeshUKLive);
	return true;
}

void MeshUKProbeUserClient::releaseDirectMappingsLockedSafe() {
	if (!fSessionLock) {
		return;
	}
	IOLockLock(fSessionLock);
	IOMemoryDescriptor *descs[] = {fTxDescMem, fTxDevMem, fRxDescMem, fRxDevMem};
	MeshUKDirectMap *maps[] = {fDirectMaps[0], fDirectMaps[1], fDirectMaps[2], fDirectMaps[3]};
	fTxDescMem = fTxDevMem = fRxDescMem = fRxDevMem = nullptr;
	fDirectMappedMask = 0;
	for (uint32_t i = 0; i < 4u; ++i) {
		fDirectMaps[i] = nullptr;
	}
	IOLockUnlock(fSessionLock);
	for (uint32_t i = 0; i < 4u; ++i) {
		if (maps[i]) {
			if (auto *mapping = maps[i]->takeMapping()) {
				auto *listed = removeMappingForDescriptor(mapping->getMemoryDescriptor());
				mapping->unmap();
				if (listed && listed != mapping) {
					listed->unmap();
				}
				OSSafeReleaseNULL(listed);
				mapping->release();
			}
			maps[i]->release();
		}
		OSSafeReleaseNULL(descs[i]);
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

static void clearArenaDMA(IODMACommand *dma) {
	if (dma) {
		dma->clearMemoryDescriptor();
		dma->release();
	}
}

void MeshUKProbeUserClient::destroyArenaBinding(MeshUKArenaBinding *binding) {
	if (!binding) {
		return;
	}
	auto *shared = binding->shared;
	if (shared) {
		shared->enterDMA();
	}
	clearArenaDMA(binding->txDMA);
	clearArenaDMA(binding->rxDMA);
	if (shared) {
		shared->leaveDMA();
		fProvider->releaseVolume(shared, binding->volumeUser);
	}
	if (binding->privateMD) {
		completePinnedMemory(binding->privateMD, binding->bytes);
	}
	OSSafeReleaseNULL(binding->txMapper);
	OSSafeReleaseNULL(binding->rxMapper);
	IOFree(binding, sizeof(*binding));
}

MeshUKProbeUserClient::MeshUKArenaBinding *MeshUKProbeUserClient::retireArenaBindingLocked(
    MeshUKArenaBinding *binding) {
	if (binding && (fRingsStarted || fDirectMappedMask != 0)) {
		binding->nextRetired = fRetiredBindings;
		fRetiredBindings = binding;
		++fRetiredCount;
		return nullptr;
	}
	return binding;
}

void MeshUKProbeUserClient::unpinArenaSlotLockedSafe(uint32_t slot) {
	IOLockLock(fSessionLock);
	auto *binding = retireArenaBindingLocked(fArenaSlots[slot]);
	fArenaSlots[slot] = nullptr;
	IOLockUnlock(fSessionLock);
	destroyArenaBinding(binding);
}

void MeshUKProbeUserClient::unpinArenaLockedSafe() {
	if (!fSessionLock) {
		return;
	}
	for (uint32_t i = 0; i < MESH_UK_MAX_ARENA_EXTENTS; ++i) {
		unpinArenaSlotLockedSafe(i);
	}
	IOLockLock(fSessionLock);
	const bool reclaim = !fRingsStarted && fDirectMappedMask == 0;
	auto *retired = reclaim ? fRetiredBindings : nullptr;
	const uint64_t count = reclaim ? fRetiredCount : 0;
	if (reclaim) {
		fRetiredBindings = nullptr;
		fRetiredCount = 0;
	}
	IOLockUnlock(fSessionLock);
	for (uint64_t i = 0; i < count; ++i) {
		auto *next = retired->nextRetired;
		destroyArenaBinding(retired);
		retired = next;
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
	// Strict DART teardown order (K4): clearMemoryDescriptor -> complete -> release.
	if (dma) {
		dma->clearMemoryDescriptor();
		dma->release();
	}
	if (md) {
		completePinnedMemory(md, prevBytes);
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
	uint64_t bytes = 0;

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
		bytes = fWireBufBytes;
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
		completePinnedMemory(txMD, bytes, kIODirectionOut);
	}
	if (rxMD) {
		completePinnedMemory(rxMD, bytes, kIODirectionIn);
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

void MeshUKProbeUserClient::quiesceSession(MeshUKVolumeUser **pending) {
	if (!fSessionLock) {
		return;
	}
	bool run = false;
	for (uint32_t i = 0; i < 501u; ++i) {
		IOLockLock(fSessionLock);
		fQuiesced = true;
		const bool done = fQuiesceDone;
		run = !done && !fQuiescing && !fMethodActive;
		if (run) {
			fQuiescing = true;
		}
		IOLockUnlock(fSessionLock);
		if (done) {
			return;
		}
		if (run) {
			break;
		}
		IOSleep(10);
	}
	if (!run) {
		return;
	}
	if (fProvider) {
		fProvider->transitionState(kMeshUKDraining);
	}
	detachEventsLockedSafe();
	IOLockLock(fSessionLock);
	if (fInflightDoorbell != 0) {
		IOLockSleep(fSessionLock, &fInflightDoorbell, THREAD_UNINT);
	}
	IOLockUnlock(fSessionLock);
	releaseDirectMappingsLockedSafe();
	releaseRingsLockedSafe();
	releaseWireCmdsLockedSafe();
	releasePathsLockedSafe(3u);
	unpinArenaLockedSafe();
	unpinBufferLockedSafe();

	MeshUKVolumeUser *local = nullptr;
	if (fProvider) {
		fProvider->retireVolumes(this, 0, pending ? *pending : local);
		fProvider->transitionState(kMeshUKDormant);
	}
	IOLockLock(fSessionLock);
	fQuiesceDone = true;
	fQuiescing = false;
	IOLockUnlock(fSessionLock);
	if (!pending) {
		quiesceVolumeUsers(local);
	}
}

void MeshUKProbeUserClient::quiesceVolumeUsers(MeshUKVolumeUser *pending) {
	for (auto *user = pending; user != nullptr; user = pending) {
		pending = user->next;
		user->client->quiesceSession(&pending);
		user->client->release();
		IOFree(user, sizeof(*user));
	}
}

void MeshUKProbeUserClient::stop(IOService *provider) {
	quiesceSession();
	IOUserClient::stop(provider);
}

void MeshUKProbeUserClient::free() {
	quiesceSession();
	if (fSessionLock) {
		IOLockFree(fSessionLock);
		fSessionLock = nullptr;
	}
	OSSafeReleaseNULL(fProvider);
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
	const uint32_t bit = 1u << type;
	IOMemoryDescriptor *md = nullptr;
	IOLockLock(fSessionLock);
	const bool mapped = (fDirectMappedMask & bit) != 0;
	if (!mapped && !fQuiesced && fDirectMode && fRingsStarted) {
		IOMemoryDescriptor *descs[] = {fTxDescMem, fTxDevMem, fRxDescMem, fRxDevMem};
		md = descs[type];
		if (md) {
			md->retain();
		}
	}
	IOLockUnlock(fSessionLock);
	if (!md) {
		return mapped ? kIOReturnExclusiveAccess : kIOReturnNotReady;
	}

	auto *desc = new MeshUKDirectMap;
	const bool initialized = desc && desc->initWithBacking(md);
	IOLockLock(fSessionLock);
	IOMemoryDescriptor *descs[] = {fTxDescMem, fTxDevMem, fRxDescMem, fRxDevMem};
	const bool publish = initialized && !fQuiesced && fDirectMode && fRingsStarted &&
	                     !(fDirectMappedMask & bit) && descs[type] == md;
	if (publish) {
		fDirectMaps[type] = desc;
		desc->retain();
		fDirectMappedMask |= bit;
	}
	IOLockUnlock(fSessionLock);
	md->release();
	if (!publish) {
		OSSafeReleaseNULL(desc);
		return initialized ? kIOReturnAborted : kIOReturnNoMemory;
	}
	*options = (type & 1u) ? kIOMapInhibitCache : kIOMapDefaultCache;
	*memory = desc;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                                               IOExternalMethodDispatch *dispatch, OSObject *target,
                                               void *reference) {
	if (selector >= kMeshUKSelCount) {
		return kIOReturnUnsupported;
	}
	const bool guarded = selector != kMeshUKSelStatus && selector != kMeshUKSelCountControllers &&
	                     selector != kMeshUKSelCaps && selector != kMeshUKSelQuiesce &&
	                     selector != kMeshUKSelVolumeUnpin;
	if (guarded) {
		IOLockLock(fSessionLock);
		const bool ready = !fQuiesced && !fMethodActive;
		if (ready) {
			fMethodActive = true;
		}
		IOLockUnlock(fSessionLock);
		if (!ready) {
			return kIOReturnNotReady;
		}
	}
	const IOReturn result = IOUserClient::externalMethod(
	    selector, args, const_cast<IOExternalMethodDispatch *>(&sMethods[selector]), this, nullptr);
	if (guarded) {
		IOLockLock(fSessionLock);
		fMethodActive = false;
		const bool needsQuiesce = fQuiesced && !fQuiesceDone && !fQuiescing;
		IOLockUnlock(fSessionLock);
		if (needsQuiesce) {
			quiesceSession();
		}
	}
	return result;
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
	IOThunderboltTransmitQueue *txq = nullptr;
	IOThunderboltTransmitCommand *txCmd = nullptr;
	uint64_t maxBytes = 0;
	IOLockLock(self->fSessionLock);
	if (!self->fQuiesced && self->fTxQueue && self->fWireTxCmds[slot]) {
		txq = self->fTxQueue;
		txCmd = self->fWireTxCmds[slot];
		maxBytes = self->fWireBufBytes;
		++self->fInflightDoorbell;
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
	if (txCmd) {
		txCmd->release();
		txq->release();
		IOLockLock(self->fSessionLock);
		if (--self->fInflightDoorbell == 0) {
			IOLockWakeup(self->fSessionLock, &self->fInflightDoorbell, true);
		}
		IOLockUnlock(self->fSessionLock);
	}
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

	IOMemoryDescriptor *md = nullptr;
	IOReturn kr = preparePinnedMemory(target->fTask, va, len, md);
	if (kr != kIOReturnSuccess) {
		mapper->release();
		return kr;
	}

	const uint64_t pgSz = mapper->getPageSize();
	const UInt32 dmaAlign = (pgSz >= 4096ULL && pgSz <= 65536ULL) ? static_cast<UInt32>(pgSz) : 16384u;
	IODMACommand *dma = IODMACommand::withSpecification(
	    IODMACommand::OutputHost64, 64, 0, IODMACommand::kMapped, 0, dmaAlign, mapper, nullptr);
	if (!dma) {
		completePinnedMemory(md, len);
		mapper->release();
		return kIOReturnNoMemory;
	}
	kr = dma->setMemoryDescriptor(md, true);
	if (kr != kIOReturnSuccess) {
		dma->release();
		completePinnedMemory(md, len);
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
		completePinnedMemory(md, len);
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
	}
	IOLockUnlock(target->fSessionLock);

	if (quiesced) {
		dma->clearMemoryDescriptor();
		dma->release();
		completePinnedMemory(md, len);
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

	IOMemoryDescriptor *txMD = nullptr;
	IOMemoryDescriptor *rxMD = nullptr;
	IOReturn kr = preparePinnedMemory(target->fTask, txVA, bufBytes, txMD, kIODirectionOut);
	if (kr == kIOReturnSuccess) {
		kr = preparePinnedMemory(target->fTask, rxVA, bufBytes, rxMD, kIODirectionIn);
	}
	if (kr != kIOReturnSuccess) {
		if (txMD) {
			completePinnedMemory(txMD, bufBytes, kIODirectionOut);
		}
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
		completePinnedMemory(txMD, bufBytes, kIODirectionOut);
		completePinnedMemory(rxMD, bufBytes, kIODirectionIn);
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
		completePinnedMemory(txMD, bufBytes, kIODirectionOut);
		completePinnedMemory(rxMD, bufBytes, kIODirectionIn);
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

static IOReturn bindArenaDMA(IOMapper *mapper, IOMemoryDescriptor *md, uint64_t bytes,
                             IODMACommand *&dma, uint64_t &iova) {
	if (!mapper) {
		return kIOReturnNoDevice;
	}
	const auto *meta = mapper->getMetaClass();
	if (meta && strcmp(meta->getClassName(), "IOThunderboltMultiMapper") == 0) {
		return kIOReturnUnsupported;
	}
	const uint64_t page = mapper->getPageSize();
	const UInt32 align = page >= 4096 && page <= 65536 ? static_cast<UInt32>(page) : 16384u;
	dma = IODMACommand::withSpecification(
	    IODMACommand::OutputHost64, 64, 0, IODMACommand::kMapped, 0, align, mapper, nullptr);
	if (!dma) {
		return kIOReturnNoMemory;
	}
	IOReturn kr = dma->setMemoryDescriptor(md, true);
	if (kr != kIOReturnSuccess) {
		return kr;
	}
	UInt64 offset = 0;
	UInt32 count = 1;
	IODMACommand::Segment64 segment {};
	kr = dma->gen64IOVMSegments(&offset, &segment, &count);
	if (kr != kIOReturnSuccess || count != 1 || segment.fLength != bytes) {
		return kIOReturnNotAligned;
	}
	iova = segment.fIOVMAddr;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::pinArenaSlot(uint64_t slot, uint64_t va, uint64_t bytes,
                                             uint64_t dir, uint64_t handle, uint64_t *output, bool legacy) {
	if (slot >= MESH_UK_MAX_ARENA_EXTENTS || dir == 0 || dir > 3 ||
	    (handle == 0 && (!fTask || !validArenaRange(va, bytes)))) {
		return kIOReturnBadArgument;
	}
	if (!fTxQueue || !fRxQueue) {
		return kIOReturnNotReady;
	}
	auto *shared = handle ? fProvider->retainVolume(handle) : nullptr;
	if (handle && !shared) {
		return kIOReturnNotFound;
	}
	auto *old = fArenaSlots[slot];
	const bool same = !legacy && old && (shared ? old->shared == shared :
	                          !old->shared && old->privateVa == va && old->bytes == bytes);
	const uint32_t existing = same ? old->dirMask : 0;
	const uint32_t missing = static_cast<uint32_t>(dir) & ~existing;
	const uint32_t combined = existing | missing;
	MeshUKArenaBinding staged {};
	MeshUKArenaBinding *fresh = nullptr;
	MeshUKVolumeUser *user = nullptr;
	MeshUKArenaBinding *replaced = nullptr;
	IOReturn kr = kIOReturnSuccess;
	staged.bytes = shared ? shared->bytes : bytes;
	if (!same) {
		fresh = static_cast<MeshUKArenaBinding *>(IOMallocZero(sizeof(*fresh)));
		if (shared) {
			user = static_cast<MeshUKVolumeUser *>(IOMallocZero(sizeof(*user)));
		}
		if (!fresh || (shared && !user)) {
			kr = kIOReturnNoMemory;
		} else if (!shared) {
			kr = preparePinnedMemory(fTask, va, bytes, staged.privateMD);
		}
	}
	if (kr == kIOReturnSuccess && missing != 0) {
		if (missing & 1u) {
			staged.txMapper = fTxQueue->copyMapper();
		}
		if (missing & 2u) {
			staged.rxMapper = fRxQueue->copyMapper();
		}
		auto *tx = missing & 1u ? staged.txMapper : (same ? old->txMapper : nullptr);
		auto *rx = missing & 2u ? staged.rxMapper : (same ? old->rxMapper : nullptr);
		staged.sharedMapper = combined == 3u && tx && tx == rx;
		auto *md = shared ? shared->md : (same ? old->privateMD : staged.privateMD);
		if (shared) {
			shared->enterDMA();
		}
		if (missing & 1u) {
			if (staged.sharedMapper && (existing & 2u)) {
				staged.txIova = old->rxIova;
			} else {
				kr = bindArenaDMA(tx, md, staged.bytes, staged.txDMA, staged.txIova);
			}
		}
		if (kr == kIOReturnSuccess && (missing & 2u)) {
			if (staged.sharedMapper) {
				staged.rxIova = existing & 1u ? old->txIova : staged.txIova;
			} else {
				kr = bindArenaDMA(rx, md, staged.bytes, staged.rxDMA, staged.rxIova);
			}
		}
		if (shared) {
			shared->leaveDMA();
		}
	}

	if (kr == kIOReturnSuccess) {
		IOLockLock(fSessionLock);
		if (shared) {
			IOLockLock(fProvider->fVolLock);
		}
		if (fQuiesced || (shared && shared->retired)) {
			kr = kIOReturnAborted;
		} else {
			auto *binding = same ? old : fresh;
			if (!same) {
				*binding = staged;
				binding->privateVa = va;
				if (shared) {
					user->client = this;
					retain();
					user->prev = &shared->users;
					user->next = shared->users;
					if (user->next) {
						user->next->prev = &user->next;
					}
					shared->users = user;
					binding->shared = shared;
					binding->volumeUser = user;
				}
				fArenaSlots[slot] = binding;
				replaced = retireArenaBindingLocked(old);
			}
			if (missing & 1u) {
				binding->txDMA = staged.txDMA;
				binding->txMapper = staged.txMapper;
				binding->txIova = staged.txIova;
			}
			if (missing & 2u) {
				binding->rxDMA = staged.rxDMA;
				binding->rxMapper = staged.rxMapper;
				binding->rxIova = staged.rxIova;
			}
			if (missing != 0) {
				binding->sharedMapper = staged.sharedMapper;
				if (staged.sharedMapper && (existing & 2u)) {
					binding->txDMA = binding->rxDMA;
					binding->rxDMA = nullptr;
				}
				binding->dirMask = combined;
			}
			output[0] = binding->txIova;
			output[1] = binding->rxIova;
			output[2] = (static_cast<uint64_t>(combined & 1u) << 32) | ((combined & 2u) >> 1);
			output[3] = binding->bytes;
		}
		if (shared) {
			IOLockUnlock(fProvider->fVolLock);
		}
		IOLockUnlock(fSessionLock);
	}
	if (kr != kIOReturnSuccess) {
		const bool hasDMA = staged.txDMA || staged.rxDMA;
		if (shared && hasDMA) {
			shared->enterDMA();
		}
		clearArenaDMA(staged.txDMA);
		clearArenaDMA(staged.rxDMA);
		if (shared && hasDMA) {
			shared->leaveDMA();
		}
		OSSafeReleaseNULL(staged.txMapper);
		OSSafeReleaseNULL(staged.rxMapper);
		if (staged.privateMD) {
			completePinnedMemory(staged.privateMD, staged.bytes);
		}
		if (fresh) {
			IOFree(fresh, sizeof(*fresh));
		}
		if (user) {
			IOFree(user, sizeof(*user));
		}
	}
	if (shared && (same || kr != kIOReturnSuccess)) {
		fProvider->releaseVolume(shared);
	}
	destroyArenaBinding(replaced);
	return kr;
}

IOReturn MeshUKProbeUserClient::sArenaPin(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	target->unpinArenaLockedSafe();
	return target->pinArenaSlot(0, args->scalarInput[0], args->scalarInput[1], 3, 0, args->scalarOutput);
}

IOReturn MeshUKProbeUserClient::sArenaPinExtent(MeshUKProbeUserClient *target, void *ref,
                                                IOExternalMethodArguments *args) {
	if (!target || !args) {
		return kIOReturnBadArgument;
	}
	const auto *in = args->scalarInput;
	return target->pinArenaSlot(in[0], in[1], in[2], 3, 0, args->scalarOutput, true);
}

IOReturn MeshUKProbeUserClient::sPinExtentDir(MeshUKProbeUserClient *target, void *ref,
                                              IOExternalMethodArguments *args) {
	const auto *in = args->scalarInput;
	return target->pinArenaSlot(in[0], in[1], in[2], in[3], 0, args->scalarOutput);
}

IOReturn MeshUKProbeUserClient::sUnpinSlot(MeshUKProbeUserClient *target, void *ref,
                                          IOExternalMethodArguments *args) {
	const uint64_t slot = args->scalarInput[0];
	if (slot >= MESH_UK_MAX_ARENA_EXTENTS) {
		return kIOReturnBadArgument;
	}
	target->unpinArenaSlotLockedSafe(static_cast<uint32_t>(slot));
	args->scalarOutput[0] = 1;
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sVolumePin(MeshUKProbeUserClient *target, void *ref,
                                           IOExternalMethodArguments *args) {
	const auto *in = args->scalarInput;
	if (!target->fTask || in[0] >= MESH_UK_MAX_ARENA_EXTENTS || !validArenaRange(in[1], in[2])) {
		return kIOReturnBadArgument;
	}
	auto *extent = static_cast<MeshUKSharedExtent *>(IOMallocZero(sizeof(MeshUKSharedExtent)));
	if (!extent) {
		return kIOReturnNoMemory;
	}
	extent->owner = target;
	extent->ownerSlot = static_cast<uint32_t>(in[0]);
	extent->sourceTask = target->fTask;
	extent->bytes = in[2];
	extent->refCount = 1;
	task_reference(extent->sourceTask);
	extent->cmdLock = IOLockAlloc();
	IOReturn kr = extent->cmdLock ?
	    preparePinnedMemory(extent->sourceTask, in[1], in[2], extent->md) : kIOReturnNoMemory;
	uint64_t handle = 0;
	if (kr == kIOReturnSuccess) {
		IOLockLock(target->fSessionLock);
		kr = target->fQuiesced ? kIOReturnAborted : target->fProvider->publishVolume(extent, handle);
		IOLockUnlock(target->fSessionLock);
	}
	if (kr != kIOReturnSuccess) {
		target->fProvider->releaseVolume(extent);
		return kr;
	}
	args->scalarOutput[0] = handle;
	args->scalarOutput[1] = in[2];
	return kIOReturnSuccess;
}

IOReturn MeshUKProbeUserClient::sVolumeAttach(MeshUKProbeUserClient *target, void *ref,
                                              IOExternalMethodArguments *args) {
	const auto *in = args->scalarInput;
	if (in[1] == 0) {
		return kIOReturnBadArgument;
	}
	return target->pinArenaSlot(in[0], 0, 0, in[2], in[1], args->scalarOutput);
}

IOReturn MeshUKProbeUserClient::sVolumeUnpin(MeshUKProbeUserClient *target, void *ref,
                                             IOExternalMethodArguments *args) {
	const uint64_t handle = args->scalarInput[0];
	if (handle == 0) {
		return kIOReturnBadArgument;
	}
	MeshUKVolumeUser *pending = nullptr;
	if (!target->fProvider->retireVolumes(target, handle, pending)) {
		return kIOReturnNotFound;
	}
	quiesceVolumeUsers(pending);
	args->scalarOutput[0] = 1;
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
KMOD_EXPLICIT_DECL(io.mesh.MeshUKProbe, "0.8.0", _start, _stop)

__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
}
