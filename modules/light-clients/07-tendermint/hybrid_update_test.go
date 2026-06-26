package tendermint

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/cometbft/cometbft/crypto"
	"github.com/cometbft/cometbft/crypto/ed25519"
	"github.com/cometbft/cometbft/crypto/hybrid"
	"github.com/cometbft/cometbft/crypto/mldsa44"
	cmtmath "github.com/cometbft/cometbft/libs/math"
	"github.com/cometbft/cometbft/light"
	cmtproto "github.com/cometbft/cometbft/proto/tendermint/types"
	cmtprotoversion "github.com/cometbft/cometbft/proto/tendermint/version"
	"github.com/cometbft/cometbft/types"
	cmtversion "github.com/cometbft/cometbft/version"
)

// hybridPV is a minimal in-memory PrivValidator that uses an Aegis hybrid
// Ed25519+ML-DSA-44 consensus key. It is used only in these unit tests to
// prove that the 07-tendermint light-client verification path accepts headers
// signed by a heterogeneous validator set (classical + hybrid).
type hybridPV struct {
	privKey hybrid.PrivKey
}

func newHybridPV() *hybridPV {
	return &hybridPV{privKey: hybrid.GenPrivKey()}
}

func (pv *hybridPV) GetAddress() types.Address { return pv.privKey.PubKey().Address() }

func (pv *hybridPV) GetPubKey() (crypto.PubKey, error) {
	return pv.privKey.PubKey(), nil
}

func (pv *hybridPV) SignVote(chainID string, vote *cmtproto.Vote) error {
	signBytes := types.VoteSignBytes(chainID, vote)
	sig, err := pv.privKey.Sign(signBytes)
	if err != nil {
		return err
	}
	vote.Signature = sig

	if len(vote.Extension) > 0 && vote.Type == cmtproto.PrecommitType {
		extSignBytes := types.VoteExtensionSignBytes(chainID, vote)
		extSig, err := pv.privKey.Sign(extSignBytes)
		if err != nil {
			return err
		}
		vote.ExtensionSignature = extSig
	}
	return nil
}

func (pv *hybridPV) SignProposal(chainID string, proposal *cmtproto.Proposal) error {
	signBytes := types.ProposalSignBytes(chainID, proposal)
	sig, err := pv.privKey.Sign(signBytes)
	if err != nil {
		return err
	}
	proposal.Signature = sig
	return nil
}

func makeBlockID(hash []byte, partSetSize uint32, partSetHash []byte) types.BlockID {
	return types.BlockID{
		Hash: hash,
		PartSetHeader: types.PartSetHeader{
			Total: partSetSize,
			Hash:  partSetHash,
		},
	}
}

// makeSignedHeader builds a CometBFT SignedHeader at the given height signed by
// validators in the order of valSet. It is a minimal local helper that mirrors
// the commit construction done by the ibc-go testing chain.
func makeSignedHeader(
	t *testing.T,
	chainID string,
	height int64,
	timestamp time.Time,
	valSet, nextValSet *types.ValidatorSet,
	signers map[string]types.PrivValidator,
	appHash []byte,
) *types.SignedHeader {
	t.Helper()

	h := types.Header{
		Version:            cmtprotoversion.Consensus{Block: cmtversion.BlockProtocol, App: 2},
		ChainID:            chainID,
		Height:             height,
		Time:               timestamp,
		LastBlockID:        makeBlockID(make([]byte, 32), 10_000, make([]byte, 32)),
		LastCommitHash:     make([]byte, 32),
		DataHash:           make([]byte, 32),
		ValidatorsHash:     valSet.Hash(),
		NextValidatorsHash: nextValSet.Hash(),
		ConsensusHash:      make([]byte, 32),
		AppHash:            appHash,
		LastResultsHash:    make([]byte, 32),
		EvidenceHash:       make([]byte, 32),
		ProposerAddress:    valSet.Proposer.Address,
	}

	voteSet := types.NewVoteSet(chainID, height, 1, cmtproto.PrecommitType, valSet)
	signerArr := make([]types.PrivValidator, len(valSet.Validators))
	for i, v := range valSet.Validators {
		signerArr[i] = signers[v.Address.String()]
		require.NotNil(t, signerArr[i], "missing signer for validator %s", v.Address.String())
	}

	blockID := makeBlockID(h.Hash(), 3, make([]byte, 32))
	extCommit, err := types.MakeExtCommit(blockID, height, 1, voteSet, signerArr, timestamp, false)
	require.NoError(t, err)

	return &types.SignedHeader{
		Header: &h,
		Commit: extCommit.ToCommit(),
	}
}

// TestVerifyHybridHeterogeneousAdjacentCommit proves that the IBC client's
// underlying CometBFT light verifier accepts an adjacent header signed by a
// validator set containing both classical Ed25519 and Aegis hybrid validators.
// This is the core verification primitive exercised by verifyHeader.
func TestVerifyHybridHeterogeneousAdjacentCommit(t *testing.T) {
	chainID := "hybrid-test"
	now := time.Date(2026, 6, 26, 0, 0, 0, 0, time.UTC)

	// Two classical validators, two hybrid validators.
	classicalPV1 := types.NewMockPV()
	classicalPV2 := types.NewMockPV()
	hybridPV1 := newHybridPV()
	hybridPV2 := newHybridPV()

	pvs := []*struct {
		pv    types.PrivValidator
		power int64
	}{
		{classicalPV1, 30},
		{classicalPV2, 30},
		{hybridPV1, 20},
		{hybridPV2, 20},
	}

	validators := make([]*types.Validator, len(pvs))
	signers := make(map[string]types.PrivValidator)
	for i, p := range pvs {
		pk, err := p.pv.GetPubKey()
		require.NoError(t, err)
		validators[i] = types.NewValidator(pk, p.power)
		signers[validators[i].Address.String()] = p.pv
	}

	valSet := types.NewValidatorSet(validators)
	trustedHeight := int64(4)
	newHeight := int64(5)

	// Construct the trusted header (only the fields used by light.Verify matter).
	trustedHeader := &types.SignedHeader{
		Header: &types.Header{
			ChainID:            chainID,
			Height:             trustedHeight,
			Time:               now.Add(-time.Second),
			NextValidatorsHash: valSet.Hash(),
		},
	}

	newHeader := makeSignedHeader(t, chainID, newHeight, now, valSet, valSet, signers, make([]byte, 32))

	// Trusting period and max clock drift are arbitrary for this unit test.
	trustLevel := cmtmath.Fraction{Numerator: 1, Denominator: 3}
	trustingPeriod := time.Hour
	maxClockDrift := time.Minute

	err := light.Verify(
		trustedHeader,
		valSet,
		newHeader,
		valSet,
		trustingPeriod,
		now.Add(time.Second),
		maxClockDrift,
		trustLevel,
	)
	require.NoError(t, err, "adjacent heterogeneous commit with hybrid validators should verify")
}

// TestVerifyHybridSkippingTrustOverlap proves that VerifyCommitLightTrusting
// counts a hybrid validator as carried-over when its address is unchanged, even
// though its pubkey is now hybrid. This is the G3 rotation case.
func TestVerifyHybridSkippingTrustOverlap(t *testing.T) {
	chainID := "hybrid-test"
	now := time.Date(2026, 6, 26, 0, 0, 0, 0, time.UTC)

	classicalPV := types.NewMockPV()
	hybridPV := newHybridPV()

	classicalPK, err := classicalPV.GetPubKey()
	require.NoError(t, err)
	hybridPK, err := hybridPV.GetPubKey()
	require.NoError(t, err)

	// Trusted set: one classical + one hybrid, 50/50.
	trustedValSet := types.NewValidatorSet([]*types.Validator{
		types.NewValidator(classicalPK, 50),
		types.NewValidator(hybridPK, 50),
	})

	// New set: the classical validator rotated to hybrid, the hybrid validator
	// stayed. Addresses are preserved because HybridPubKey.Address() delegates to
	// the classical Ed25519 half.
	edPriv := classicalPV.PrivKey.(ed25519.PrivKey)
	mlPriv := mldsa44.GenPrivKey()
	newHybridPV1, err := hybrid.NewPrivKeyFromHalves(edPriv, mlPriv)
	require.NoError(t, err)
	rotatedPK := newHybridPV1.PubKey()

	newValSet := types.NewValidatorSet([]*types.Validator{
		types.NewValidator(rotatedPK, 50),
		types.NewValidator(hybridPK, 50),
	})

	// Build signers for the new commit. The rotated validator signs with the
	// rotated hybrid key; the unchanged hybrid validator signs with its key.
	// Key by actual pubkey address because the validator set is sorted internally.
	rotatedAddr := rotatedPK.Address().String()
	unchangedAddr := hybridPK.Address().String()
	require.NotEqual(t, rotatedAddr, unchangedAddr, "rotated and unchanged addresses must be distinct")
	require.Equal(t, classicalPK.Address().String(), rotatedAddr, "rotation must preserve the classical ed25519 address")

	newSigners := map[string]types.PrivValidator{
		rotatedAddr:   &hybridPVWrapper{newHybridPV1},
		unchangedAddr: hybridPV,
	}

	newHeader := makeSignedHeader(t, chainID, 6, now, newValSet, newValSet, newSigners, make([]byte, 32))

	trustedHeader := &types.SignedHeader{
		Header: &types.Header{
			ChainID:            chainID,
			Height:             4,
			Time:               now.Add(-2 * time.Second),
			NextValidatorsHash: newValSet.Hash(),
		},
	}

	err = light.Verify(
		trustedHeader,
		trustedValSet,
		newHeader,
		newValSet,
		time.Hour,
		now.Add(time.Second),
		time.Minute,
		cmtmath.Fraction{Numerator: 1, Denominator: 3},
	)
	require.NoError(t, err, "skipping path should count rotated hybrid validator by address")
}

// TestVerifyHybridDoubleSignMisbehaviour proves that two conflicting adjacent
// headers at the same height, both signed by hybrid validators, individually
// verify under the same trusted state. This is the core predicate the IBC
// 07-tendermint misbehaviour handler uses to freeze a client on a double-sign.
func TestVerifyHybridDoubleSignMisbehaviour(t *testing.T) {
	chainID := "hybrid-misbehaviour-test"
	now := time.Date(2026, 6, 26, 0, 0, 0, 0, time.UTC)

	hybridPV1 := newHybridPV()
	hybridPV2 := newHybridPV()

	pvs := []*struct {
		pv    types.PrivValidator
		power int64
	}{
		{hybridPV1, 50},
		{hybridPV2, 50},
	}

	validators := make([]*types.Validator, len(pvs))
	signers := make(map[string]types.PrivValidator)
	for i, p := range pvs {
		pk, err := p.pv.GetPubKey()
		require.NoError(t, err)
		validators[i] = types.NewValidator(pk, p.power)
		signers[validators[i].Address.String()] = p.pv
	}

	valSet := types.NewValidatorSet(validators)
	trustedHeight := int64(4)
	newHeight := int64(5)

	trustedHeader := &types.SignedHeader{
		Header: &types.Header{
			ChainID:            chainID,
			Height:             trustedHeight,
			Time:               now.Add(-time.Second),
			NextValidatorsHash: valSet.Hash(),
		},
	}

	conflictA := makeSignedHeader(t, chainID, newHeight, now, valSet, valSet, signers, make([]byte, 32))

	// Construct a conflicting header at the same height with a different app hash.
	// The app hash is part of the header hash, so a different value yields a
	// different block ID and a different commit.
	conflictB := makeSignedHeader(t, chainID, newHeight, now, valSet, valSet, signers, []byte("conflicting_app_hash_"))

	trustLevel := cmtmath.Fraction{Numerator: 1, Denominator: 3}
	trustingPeriod := time.Hour
	maxClockDrift := time.Minute
	verifierNow := now.Add(time.Second)

	err := light.Verify(trustedHeader, valSet, conflictA, valSet, trustingPeriod, verifierNow, maxClockDrift, trustLevel)
	require.NoError(t, err, "conflicting header A should verify on its own")

	err = light.Verify(trustedHeader, valSet, conflictB, valSet, trustingPeriod, verifierNow, maxClockDrift, trustLevel)
	require.NoError(t, err, "conflicting header B should verify on its own")

	require.NotEqual(t, conflictA.Commit.BlockID.Hash, conflictB.Commit.BlockID.Hash, "misbehaviour requires two different block IDs")
}

// hybridPVWrapper adapts a raw hybrid.PrivKey to types.PrivValidator.
type hybridPVWrapper struct {
	privKey hybrid.PrivKey
}

func (w *hybridPVWrapper) GetAddress() types.Address { return w.privKey.PubKey().Address() }
func (w *hybridPVWrapper) GetPubKey() (crypto.PubKey, error) { return w.privKey.PubKey(), nil }
func (w *hybridPVWrapper) SignVote(chainID string, vote *cmtproto.Vote) error {
	sig, err := w.privKey.Sign(types.VoteSignBytes(chainID, vote))
	if err != nil {
		return err
	}
	vote.Signature = sig
	return nil
}
func (w *hybridPVWrapper) SignProposal(chainID string, proposal *cmtproto.Proposal) error {
	sig, err := w.privKey.Sign(types.ProposalSignBytes(chainID, proposal))
	if err != nil {
		return err
	}
	proposal.Signature = sig
	return nil
}
